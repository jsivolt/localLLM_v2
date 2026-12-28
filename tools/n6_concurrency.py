#!/usr/bin/env python3
"""N6 continuous-batching / concurrency benchmark through the Gateway against the real unified llama-server.
usage: n6_concurrency.py --config np1 [--reps 3] [--only a,b] [--ctxcheck]
Every request has a correctness check; only checked requests count as successes. Results -> results/phase_n/n6_<config>.json + benchmark_results.csv"""
import argparse, glob, json, os, random, statistics as st, subprocess, sys, threading, time, uuid
import requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from n_common import *

GW = "http://127.0.0.1:8088/v1"
GWR = "http://127.0.0.1:8088"
BE = "http://127.0.0.1:8091"
READ = {"type": "function", "function": {"name": "read_file", "description": "Read a file from the workspace",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
CAM_SCHEMA = {"type": "object", "properties": {"person": {"type": "string", "enum": ["left", "center", "right", "none"]}, "light": {"type": "string", "enum": ["on", "off"]},
              "door": {"type": "string", "enum": ["open", "closed"]}}, "required": ["person", "light", "door"], "additionalProperties": False}
SHAPES = {"type": "object", "properties": {"blue_squares": {"type": "integer"}, "red_circles": {"type": "integer"}}, "required": ["blue_squares", "red_circles"], "additionalProperties": False}

_corpus = None
def corpus():
    global _corpus
    if _corpus is None:
        t = ""
        for f in sorted(glob.glob(f"{ROOT}/reports/**/*.md", recursive=True)):
            if "phase_o_single_node_optimization" in f:      # Phase O reports quote earlier test answers ("CODE <digits>") and contaminate the harness (see phase_o8_stability_report.md)
                continue
            t += open(f, errors="ignore").read() + "\n"
        _corpus = t
    return _corpus


def text_prompt(n_chars=9000):
    """~3K-token real-text context with a random needle; unique per request so the prompt cache cannot help."""
    c = corpus(); off = random.randrange(0, max(1, len(c) - n_chars)); needle = f"NX-{random.randrange(1000, 9999)}"
    body = c[off: off + n_chars]
    msgs = [{"role": "system", "content": f"You are a coding agent. Project notes (id {uuid.uuid4().hex[:8]}):\n{body}"},
            {"role": "user", "content": f"Reference code: {needle}. Begin your reply with exactly 'CODE {needle}' on its own line, then write a detailed 200-word summary of the project notes."}]
    return msgs, (lambda r: f"CODE {needle}" in (r["text"] or "")[:80] and len(r["text"]) > 400)


def mk_text(max_tokens=256):
    def f():
        m, chk = text_prompt(); return dict(messages=m, max_tokens=max_tokens, check=chk, kind="text")
    return f


def mk_image(name="count_shapes", W=1920):
    def f():
        return dict(messages=[user(f"Request {uuid.uuid4().hex[:8]}.", img_part(name, W), "Count the blue squares and the red circles. Reply as JSON.")], max_tokens=64, schema=SHAPES, kind="image",
                    check=lambda r: _j(r["text"]) == {"blue_squares": 2, "red_circles": 3})
    return f


def mk_camera():
    def f():
        return dict(messages=[user(img_part("camera_a", 1280), "Camera snapshot. Report the person position, the light state and the door state as JSON.")], max_tokens=64, schema=CAM_SCHEMA,
                    kind="camera", headers={"X-Task-Kind": "event"}, check=lambda r: _j(r["text"]) == {"person": "left", "light": "on", "door": "closed"})
    return f


def mk_video(name="event_10s_360p"):
    def f():
        return dict(messages=[user(vid_part(name), "Describe what happens in this video in about 3 sentences.")], max_tokens=160, kind="video", headers={"X-Task-Kind": "video"},
                    check=lambda r: len((r["text"] or "").strip()) > 40 and r["finish"] in ("stop", "length"))
    return f


def mk_tool():
    def f():
        return dict(messages=[{"role": "system", "content": f"You are a coding agent with tool access. Session {uuid.uuid4().hex[:6]}."},
                              user("Read main.py and tell me what function it defines. Use the read_file tool.")], max_tokens=300, tools=[READ], kind="tool",
                    check=lambda r: any(tc["function"]["name"] == "read_file" and "main.py" in tc["function"]["arguments"] for tc in r["tool_calls"]))
    return f


def mk_short(max_tokens=96):
    def f():
        a, b = random.randrange(100, 999), random.randrange(100, 999)
        return dict(messages=[{"role": "user", "content": f"Compute {a} + {b}. Reply with the number first, then one sentence of explanation."}], max_tokens=max_tokens, kind="short",
                    check=lambda r: str(a + b) in (r["text"] or "")[:200])
    return f


def _j(t):
    try:
        return json.loads(t)
    except Exception:
        return None


# ---------------------------------------------------------------- GPU sampler
class Sampler:
    def __init__(self):
        self.rows, self.stop, self.th = [], threading.Event(), None

    def _run(self):
        while not self.stop.is_set():
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
                self.rows.append([tuple(float(x) for x in l.split(",")) for l in o])
            except Exception:
                pass
            time.sleep(0.4)

    def __enter__(self):
        self.th = threading.Thread(target=self._run, daemon=True); self.th.start(); return self

    def __exit__(self, *a):
        self.stop.set(); self.th.join(timeout=5)

    def summary(self):
        if not self.rows:
            return {}
        n = len(self.rows[0])
        return {"vram_peak_mib": [int(max(r[i][1] for r in self.rows)) for i in range(n)], "util_avg": [round(st.mean(r[i][0] for r in self.rows), 1) for i in range(n)],
                "util_max": [int(max(r[i][0] for r in self.rows)) for i in range(n)], "power_max_w": [round(max(r[i][2] for r in self.rows), 1) for i in range(n)], "samples": len(self.rows)}


# ---------------------------------------------------------------- runner
def run_req(role, client, spec, delay, out, t_ref):
    time.sleep(delay)
    hd = dict(spec.get("headers") or {}); hd["X-Session-Id"] = f"n6-{role}-{uuid.uuid4().hex[:6]}" if client not in ("camera_front", "camera_garage", "batch_video", "printer_p1s") else ""
    if not hd["X-Session-Id"]:
        hd.pop("X-Session-Id")
    t0 = time.perf_counter()
    r = chat(GW, gw_key(client), spec["messages"], stream=True, max_tokens=spec["max_tokens"], tools=spec.get("tools"), schema=spec.get("schema"), headers=hd, timeout=900)
    tm = r["timings"] or {}
    try:
        ok = bool(r["ok"] and spec["check"](r))
    except Exception:
        ok = False
    qs = None
    try:
        tid = {k.lower(): v for k, v in r["headers"].items()}.get("x-task-id")
        if tid:
            qs = requests.get(f"{GWR}/api/tasks/{tid}", headers={"Authorization": "Bearer " + gw_key("admin")}, timeout=5).json().get("queue_wait_s")
    except Exception:
        pass
    out.append(dict(role=role, client=client, kind=spec["kind"], start_s=round(t0 - t_ref, 3), ok=ok, status=r["status"], http_ok=r["ok"], error=(r["error"] or "")[:160],
                    fail_text=None if ok else ((r["text"] or "")[:140] + f" | finish={r['finish']} len={len(r['text'] or '')}"), queue_s=qs, ttft_s=r["ttft_s"], e2e_s=round(r["e2e_s"], 3),
                    prompt_n=tm.get("prompt_n"), cache_n=tm.get("cache_n"), pp_tps=tm.get("prompt_per_second"), tg_tps=tm.get("predicted_per_second"), completion_tokens=(r["usage"] or {}).get("completion_tokens"),
                    draft_n=tm.get("draft_n"), draft_acc_n=tm.get("draft_n_accepted"), prompt_tokens=(r["usage"] or {}).get("prompt_tokens")))


def scenario(name, parts, rep, cfg):
    """parts: list of (role, client, builder, delay_s)"""
    out, ths = [], []
    specs = [(role, client, b(), d) for role, client, b, d in parts]      # build prompts before the clock starts
    with Sampler() as smp:
        t_ref = time.perf_counter()
        for role, client, spec, d in specs:
            t = threading.Thread(target=run_req, args=(role, client, spec, d, out, t_ref)); t.start(); ths.append(t)
        for t in ths: t.join()
        wall = time.perf_counter() - t_ref
    toks = sum((o["completion_tokens"] or 0) for o in out if o["ok"])
    res = dict(scenario=name, rep=rep, wall_s=round(wall, 3), agg_tps=round(toks / wall, 2), n=len(out), n_ok=sum(o["ok"] for o in out), reqs=sorted(out, key=lambda o: o["start_s"]), gpu=smp.summary())
    cd = [o for o in out if o["draft_n"]]
    if cd:
        res["draft_acc"] = round(sum(o["draft_acc_n"] or 0 for o in cd) / max(1, sum(o["draft_n"] for o in cd)), 3)
    print(f"[{cfg}] {name} rep{rep} wall={res['wall_s']}s agg={res['agg_tps']} tok/s ok={res['n_ok']}/{res['n']} vram={res['gpu'].get('vram_peak_mib')}", flush=True)
    for o in res["reqs"]:
        print(f"     {o['role']:<8} {o['kind']:<6} ok={o['ok']} q={o['queue_s']} ttft={o['ttft_s'] and round(o['ttft_s'], 2)} e2e={o['e2e_s']} tg={o['tg_tps'] and round(o['tg_tps'], 1)} pp={o['pp_tps'] and round(o['pp_tps'])} {o['error']} {o['fail_text'] or ''}", flush=True)
    for o in out:
        log_row("N6", cfg, f"{name}:{o['role']}", rep, client=o["client"], priority="", ok=o["ok"], queue_wait_s=o["queue_s"],
                r=dict(ttft_s=o["ttft_s"], e2e_s=o["e2e_s"], usage=dict(prompt_tokens=o["prompt_tokens"], completion_tokens=o["completion_tokens"]), timings=dict(prompt_per_second=o["pp_tps"], predicted_per_second=o["tg_tps"])),
                notes=f"kind={o['kind']} agg_tps={res['agg_tps']} wall={res['wall_s']}")
    return res


def scenarios():
    C, C2 = "opencode", "opencode2"
    S = {
        "solo_coding": lambda: [("coding", C, mk_text(256), 0)],
        "solo_image": lambda: [("image", "webui", mk_image(), 0)],
        "solo_camera": lambda: [("camera", "camera_front", mk_camera(), 0)],
        "solo_video": lambda: [("video", "batch_video", mk_video(), 0)],
        "text_text": lambda: [("codingA", C, mk_text(256), 0), ("codingB", C2, mk_text(256), 0.05)],
        "text_image": lambda: [("coding", C, mk_text(256), 0), ("image", "webui", mk_image(), 0.3)],
        "image_image": lambda: [("imageA", "webui", mk_image(), 0), ("imageB", C2, mk_image("count_shapes", 1280), 0.05)],
        "text_video": lambda: [("coding", C, mk_text(256), 0), ("video", "batch_video", mk_video(), 0.3)],
        "coding_camera": lambda: [("coding", C, mk_text(300), 0), ("camera", "camera_front", mk_camera(), 1.0), ("camera2", "camera_garage", mk_camera(), 2.0)],
        "multi_stream": lambda: [("c1", C, mk_text(256), 0), ("c2", C2, mk_text(256), 0.05), ("w", "webui", mk_text(256), 0.1), ("a", "admin", mk_text(256), 0.15)],
        "tool_tool": lambda: [("toolA", C, mk_tool(), 0), ("toolB", C2, mk_tool(), 0.02), ("toolC", "webui", mk_tool(), 0.04)],
        "mtp_vision": lambda: [("coding", C, mk_text(256), 0), ("img1", "webui", mk_image(), 0.2), ("img2", C2, mk_image("count_shapes", 1280), 0.4)],
        "burst20": lambda: [(f"b{i}", [C, C2, "webui", "admin"][i % 4], mk_short(), 0.02 * i) for i in range(20)],
    }
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--only", default="")
    a = ap.parse_args()
    S = scenarios(); names = [n for n in S if not a.only or n in a.only.split(",")]
    # warm-up (kernel/encoder warm; not recorded)
    chat(GW, gw_key("opencode"), [{"role": "user", "content": "hi"}], max_tokens=4)
    chat(GW, gw_key("webui"), [user(img_part("count_shapes", 1280), "hi")], max_tokens=4)
    res = []
    path = f"{ROOT}/results/phase_n/n6_{a.config}.json"
    for n in names:
        for rep in range(1, a.reps + 1):
            res.append(scenario(n, S[n](), rep, a.config))
            json.dump(res, open(path, "w"), indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
