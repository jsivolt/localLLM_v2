#!/usr/bin/env python3
"""Phase F: MTP benchmark (off, n=1..4) on the best dual-GPU config, three realistic workloads, all correctness-gated.
 - code_gen:          short prompt / long output; generated Python is executed against unit tests
 - code_gen_think:    same, with thinking enabled (as OpenCode runs it)
 - long_prompt:       ~90% of 32K context, short answer (needle + 1..20)
 - tool_call:         2-turn coding-agent exchange with tool definitions (structured tool call + fix)
usage: phase_f.py [config names...]"""
import sys, re, json, time, subprocess, tempfile, os, http.client
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
from bench import *

CTX = 32768
CONFIGS = {"mtp_off": []}
for n in (1, 2, 3, 4):
    CONFIGS[f"mtp_n{n}"] = ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(n)]

TASKS = {
    "lru_ttl": ("Write a Python module defining class `TTLCache` with __init__(self, capacity, ttl, clock=time.monotonic), get(key, default=None), "
                "put(key, value), __len__(). LRU eviction when over capacity; entries older than ttl seconds (measured with the injected clock) "
                "are expired and must not be returned or counted by __len__. Include docstrings and type hints.",
                "import time\nt=[0.0]\nc=TTLCache(2,10,clock=lambda:t[0])\nc.put('a',1);c.put('b',2);assert c.get('a')==1\nc.put('c',3)\n"
                "assert c.get('b') is None and c.get('a')==1 and c.get('c')==3 and len(c)==2\nt[0]=11\nassert c.get('a') is None and len(c)==0\n"
                "c.put('x',1);t[0]=15;assert c.get('x')==1\n"),
    "expr_eval": ("Write a Python module defining `evaluate(expr: str) -> float` that evaluates arithmetic expressions with + - * / ** , parentheses, "
                  "unary minus and decimal numbers, with correct precedence (** is right associative) using a hand-written recursive-descent parser "
                  "(no eval/ast). Raise ValueError on malformed input and ZeroDivisionError on division by zero. Include docstrings.",
                  "assert evaluate('1+2*3')==7\nassert evaluate('(1+2)*3')==9\nassert evaluate('2**3**2')==512\nassert evaluate('-2**2')==-4 or evaluate('-2**2')==4\n"
                  "assert abs(evaluate('10/4')-2.5)<1e-9\nassert evaluate('--3')==3\nassert abs(evaluate('1.5*2')-3)<1e-9\n"
                  "for bad in ['1+','(1','*2','1 2']:\n    try:\n        evaluate(bad); raise SystemExit('no error for '+bad)\n    except ValueError: pass\n"
                  "try:\n    evaluate('1/0'); raise SystemExit('no zde')\nexcept ZeroDivisionError: pass\n"),
    "intervals": ("Write a Python module with three functions: `merge_intervals(iv)` merging overlapping or touching [start, end] integer intervals "
                  "(return sorted list of tuples), `total_covered(iv)` returning total length covered, and `gaps(iv, lo, hi)` returning the uncovered "
                  "sub-intervals inside [lo, hi]. Intervals are half-open [start, end), so an interval's length is end - start and touching intervals merge. Handle empty input, unsorted input and nested intervals. Include docstrings and examples.",
                  "T=lambda v:[tuple(x) for x in v]\nassert T(merge_intervals([]))==[]\nassert T(merge_intervals([(5,6),(1,3),(2,4),(6,8)]))==[(1,4),(5,8)]\nassert T(merge_intervals([(1,10),(2,3)]))==[(1,10)]\n"
                  "assert total_covered([(1,3),(2,5),(7,8)])==5\nassert T(gaps([(2,4),(6,7)],0,10))==[(0,2),(4,6),(7,10)]\nassert T(gaps([],0,5))==[(0,5)]\n"),
}

BUGGY_SRC = '''def average(xs):
    """Return the arithmetic mean of a non-empty list of numbers."""
    total = 0
    for x in xs:
        total += x
    return total / (len(xs) + 1)
'''
TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file from the workspace",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Overwrite a file in the workspace",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "run_tests", "description": "Run the project's test suite",
     "parameters": {"type": "object", "properties": {}}}},
]


def run_code(text, test):
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if not m:
        return False, "no code block"
    code = max(m, key=len)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py")
        open(p, "w").write(code + "\n\n" + test)
        try:
            r = subprocess.run([sys.executable, p], capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        return r.returncode == 0, (r.stderr or "")[-200:]


def code_test(srv, task, think=False):
    prompt, test = TASKS[task]
    t_from = time.time()
    extra = {"chat_template_kwargs": {"enable_thinking": think}}
    r = srv.chat_stream([{"role": "user", "content": prompt + "\nKeep it under 120 lines. Reply with a single ```python code block and nothing else."}],
                        14000 if think else 2500, temperature=0.2, extra=extra)
    ok, err = run_code(r["text"], test)
    if not ok:
        open(f"{ROOT}/logs/f_fail_{task}_{int(time.time())}.txt", "w").write(f"ERR: {err}\n\n{r['text']}")
    return {"r": r, "found": ok, "seq_ok": ok, "t_from": t_from, "prompt_tokens": r["timings"].get("prompt_n", 0),
            "text": f"[{task}] {err}"}


def post_json(srv, body, timeout=900):
    c = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=timeout)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    if r.status != 200:
        raise RuntimeError(f"{r.status}: {data[:300]}")
    return json.loads(data)


def tool_test(srv):
    t_from = time.time()
    msgs = [{"role": "system", "content": "You are a coding agent. Use the provided tools to inspect and fix code."},
            {"role": "user", "content": "The unit test for `average` in src/stats.py fails (average([2, 4, 6]) should be 4). Find and fix the bug."}]
    tot_ms = tot_n = dn = da = 0
    ttft = None
    ok = False
    why = ""
    t0 = time.time()
    for turn in range(3):
        j = post_json(srv, {"messages": msgs, "tools": TOOLS, "temperature": 0.0, "max_tokens": 1500, "cache_prompt": False,
                            "chat_template_kwargs": {"enable_thinking": False}})
        tm = j.get("timings", {})
        tot_ms += tm.get("predicted_ms", 0)
        tot_n += tm.get("predicted_n", 0)
        dn += tm.get("draft_n", 0)
        da += tm.get("draft_n_accepted", 0)
        if ttft is None:
            ttft = time.time() - t0
        m = j["choices"][0]["message"]
        tcs = m.get("tool_calls") or []
        msgs.append({k: v for k, v in m.items() if k in ("role", "content", "tool_calls")} | {"content": m.get("content") or ""})
        if not tcs:
            why = "no tool call on turn %d" % (turn + 1)
            break
        tc = tcs[0]["function"]
        try:
            args = json.loads(tc["arguments"]) if isinstance(tc["arguments"], str) else tc["arguments"]
        except Exception:
            why = "invalid JSON args"
            break
        if turn == 0:
            if tc["name"] != "read_file" or "stats" not in str(args.get("path", "")):
                why = f"turn1 wrong call {tc['name']} {args}"
                break
            msgs.append({"role": "tool", "tool_call_id": tcs[0].get("id", "call_1"), "content": BUGGY_SRC})
        elif tc["name"] == "write_file":
            body = str(args.get("content", ""))
            ok = "len(xs)" in body and "len(xs) + 1" not in body and "len(xs)+1" not in body and "stats" in str(args.get("path", ""))
            why = "" if ok else "fix not correct: " + body[-120:]
            break
        else:
            why = f"turn{turn+1} unexpected call {tc['name']}"
            break
    r = {"text": why, "ttft": ttft, "e2e": time.time() - t0, "usage": {}, "finish": "",
         "timings": {"predicted_n": tot_n, "predicted_per_second": (tot_n / (tot_ms / 1000)) if tot_ms else 0, "prompt_n": 0,
                     "prompt_per_second": 0, "draft_n": dn, "draft_n_accepted": da}}
    return {"r": r, "found": ok, "seq_ok": ok, "t_from": t_from, "prompt_tokens": 0, "text": why}


def run_mtp_config(name, runs=3):
    args = std(t=6, b=2048, ub=1024, ctx=CTX, extra=["-fitt", "64"] + CONFIGS[name])
    tag = f"F_{name}"
    try:
        with Server(args, tag) as srv:
            print(f"[{tag}] loaded in {srv.load_s:.0f}s", flush=True)
            short_tg_test(srv, 50)
            for run in range(1, runs + 1):
                for task in TASKS:
                    res = code_test(srv, task)
                    print(fmt(log_row(srv, "F", name, run, f"code_gen:{task}", CTX, res)), flush=True)
                res = code_test(srv, list(TASKS)[run - 1], think=True)
                print(fmt(log_row(srv, "F", name, run, "code_gen_think", CTX, res)), flush=True)
                res = needle_test(srv, CTX, 0.9, 0.5, max_tokens=150, n_seq=20)
                print(fmt(log_row(srv, "F", name, run, "long_prompt", CTX, res)), flush=True)
                res = tool_test(srv)
                print(fmt(log_row(srv, "F", name, run, "tool_call", CTX, res)), flush=True)
    except Exception as ex:
        print(f"[{tag}] FAILED: {ex}", flush=True)
        log_fail("F", name, CTX, args, ex)


if __name__ == "__main__":
    for name in (sys.argv[1:] or list(CONFIGS)):
        run_mtp_config(name)
