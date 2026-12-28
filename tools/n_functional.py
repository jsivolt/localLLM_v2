#!/usr/bin/env python3
"""Phase N functional suite: the same 12 checks run against llama-server (N1) or the Inference Gateway (N2).
usage: n_functional.py --url http://127.0.0.1:8091/v1 [--key-file F] [--tag N1_backend] [--priority-header-client X]"""
import argparse, json, os, re, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from n_common import *

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
RECORD = {"type": "function", "function": {"name": "record_count", "description": "Record how many objects of a colour were counted in an image",
          "parameters": {"type": "object", "properties": {"color": {"type": "string"}, "count": {"type": "integer"}}, "required": ["color", "count"]}}}
READ = {"type": "function", "function": {"name": "read_file", "description": "Read a file from the workspace",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
SHAPES = {"type": "object", "properties": {"blue_squares": {"type": "integer"}, "red_circles": {"type": "integer"}}, "required": ["blue_squares", "red_circles"], "additionalProperties": False}


def code_of(text):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def run_py(code, tests):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code + "\n\n" + tests); p = f.name
    try:
        r = subprocess.run([sys.executable, p], capture_output=True, text=True, timeout=30)
        return r.returncode == 0, (r.stderr or r.stdout)[-200:]
    finally:
        os.unlink(p)


def args_of(tc):
    try:
        return json.loads(tc["function"]["arguments"])
    except Exception:
        return None


def suite(base, key, headers=None):
    H = headers or {}
    T = []

    def add(name, fn):
        try:
            r, ok, note = fn()
        except Exception as e:
            r, ok, note = {}, False, f"EXC {type(e).__name__}: {e}"
        T.append(dict(test=name, ok=bool(ok), note=str(note)[:300], e2e=round(r.get("e2e_s", 0), 2) if r else None,
                      ttft=round(r["ttft_s"], 2) if r and r.get("ttft_s") else None, prompt_tokens=(r or {}).get("usage", {}).get("prompt_tokens"),
                      completion_tokens=(r or {}).get("usage", {}).get("completion_tokens"), status=(r or {}).get("status")))
        print(f"  {'PASS' if T[-1]['ok'] else 'FAIL'}  {name:<28} e2e={T[-1]['e2e']} ttft={T[-1]['ttft']} pt={T[-1]['prompt_tokens']} ct={T[-1]['completion_tokens']}  {T[-1]['note'][:110] if not T[-1]['ok'] else ''}", flush=True)
        return r

    def c(msgs, **kw):
        return chat(base, key, msgs, headers=H, **kw)

    def t_text():
        r = c([user("What is the capital of France? Answer with one word.")], max_tokens=16)
        return r, r["ok"] and "paris" in r["text"].lower(), r["text"][:60] or r["error"]

    def t_code():
        sysm = {"role": "system", "content": "You are a coding agent. Reply with a single python code block and no explanation."}
        r = c([sysm, user("Write a Python function is_prime(n) returning True if n is prime. Handle n<2.")], max_tokens=700)
        if not r["ok"]:
            return r, False, r["error"]
        ok, why = run_py(code_of(r["text"]), "assert is_prime(2) and is_prime(97) and not is_prime(1) and not is_prime(0) and not is_prime(91) and not is_prime(-7)\nprint('ok')")
        return r, ok, why

    def t_img1():
        r = c([user(img_part("count_shapes"), "How many blue squares are in the image? Answer with a single digit.")], max_tokens=300)
        return r, r["ok"] and r["text"].strip().startswith("2"), r["text"][:60] or r["error"]

    def t_img2():
        r = c([user(img_part("camera_a"), img_part("camera_b"), "These are two camera frames, Image 1 then Image 2. In which image is the room light ON? Answer with just 1 or 2.")], max_tokens=300)
        return r, r["ok"] and r["text"].strip().startswith("1"), r["text"][:60] or r["error"]

    def t_video():
        r = c([user(vid_part("event_5s_360p"), "A red ball moves in this video. Does it move from left to right or from right to left? Answer 'left to right' or 'right to left'.")], max_tokens=300)
        return r, r["ok"] and "left to right" in r["text"].lower(), r["text"][:80] or r["error"]

    def t_schema():
        r = c([user(img_part("count_shapes"), "Count the blue squares and red circles.")], schema=SHAPES, max_tokens=120)
        try:
            j = json.loads(r["text"]); ok = j.get("blue_squares") == 2 and j.get("red_circles") == 3
        except Exception:
            ok, j = False, r["text"][:80]
        return r, r["ok"] and ok, j

    def t_stream():
        r = c([user("Count from 1 to 5, separated by spaces, nothing else.")], stream=True, max_tokens=60)
        ok = r["ok"] and all(str(i) in r["text"] for i in range(1, 6)) and r["ttft_s"] is not None and r["usage"].get("completion_tokens")
        return r, ok, r["text"][:60] or r["error"]

    def t_tool():
        r = c([user("What is the weather in Paris right now? Use the tool.")], tools=[WEATHER], max_tokens=300)
        tcs = r["tool_calls"]; a = args_of(tcs[0]) if tcs else None
        ok = r["ok"] and tcs and tcs[0]["function"]["name"] == "get_weather" and a and "paris" in str(a.get("city", "")).lower()
        return r, ok, json.dumps(tcs)[:120] or r["error"]

    def t_tool_stream():
        r = c([user("What is the weather in Tokyo right now? Use the tool.")], tools=[WEATHER], stream=True, max_tokens=300)
        tcs = r["tool_calls"]; a = args_of(tcs[0]) if tcs else None
        ok = r["ok"] and tcs and tcs[0]["function"]["name"] == "get_weather" and a and "tokyo" in str(a.get("city", "")).lower()
        return r, ok, json.dumps(tcs)[:120] or r["error"]

    def t_img_tool():
        r = c([user(img_part("count_shapes"), "Count the blue squares in this image and record the result with the record_count tool.")], tools=[RECORD], max_tokens=400)
        tcs = r["tool_calls"]; a = args_of(tcs[0]) if tcs else None
        ok = r["ok"] and tcs and tcs[0]["function"]["name"] == "record_count" and a and a.get("count") == 2 and "blue" in str(a.get("color", "")).lower()
        return r, ok, json.dumps(tcs)[:120] or r["error"]

    def t_agent_loop():
        # agent turn 2: model gets a tool result and must answer from it
        m1 = [{"role": "system", "content": "You are a coding agent with tool access."}, user("Read main.py and tell me what function it defines. Use the read_file tool.")]
        r1 = c(m1, tools=[READ], max_tokens=300)
        if not r1["ok"] or not r1["tool_calls"]:
            return r1, False, "no tool call: " + str(r1["error"] or r1["text"][:60])
        tc = r1["tool_calls"][0]
        m2 = m1 + [{"role": "assistant", "content": r1["text"] or None, "tool_calls": [tc]},
                   {"role": "tool", "tool_call_id": tc["id"], "content": "def fibonacci_checksum(n):\n    return sum(range(n))\n"}]
        r2 = c(m2, tools=[READ], max_tokens=300)
        return r2, r2["ok"] and "fibonacci_checksum" in r2["text"], r2["text"][:80] or r2["error"]

    for n, f in [("text", t_text), ("coding_agent (code executed)", t_code), ("single_image", t_img1), ("multi_image", t_img2), ("native_video", t_video),
                 ("json_schema+image", t_schema), ("streaming", t_stream), ("tool_calling", t_tool), ("tool_calling_stream", t_tool_stream),
                 ("image+tool_calling", t_img_tool), ("agent_tool_loop", t_agent_loop)]:
        add(n, f)
    return T


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--url", required=True); ap.add_argument("--key-file"); ap.add_argument("--tag", default="N1")
    ap.add_argument("--out"); ap.add_argument("--client-header", default=None); ap.add_argument("--gw-client", default=None)
    a = ap.parse_args()
    key = gw_key(a.gw_client) if a.gw_client else read_key(a.key_file)
    print(f"== functional suite {a.tag} -> {a.url}", flush=True)
    res = suite(a.url, key)
    n = sum(t["ok"] for t in res)
    print(f"RESULT {n}/{len(res)} passed")
    for t in res:
        log_row(a.tag, "functional", t["test"], 1, ok=t["ok"], r=dict(e2e_s=t["e2e"] or 0, ttft_s=t["ttft"], status=t["status"], usage=dict(prompt_tokens=t["prompt_tokens"], completion_tokens=t["completion_tokens"])), notes=t["note"][:120])
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
