#!/usr/bin/env python3
"""Phase J8: continuous mixed-load stability test against a RUNNING server (never starts/stops one).
usage: phase_j8_stress.py PORT MINUTES LABEL [CTX]
Cycle (all answers correctness-checked): short digits, tool call, ~60%-ctx needle, short code task (executed), follow-up on the same long doc
(prompt cache), and every 4th cycle a >=90%-ctx needle. The API key is read from configs/api_key and never printed.
Rows: results/phase_j/stability.csv. Exit code 1 if any request failed or answered incorrectly."""
import sys, time, json, random, csv, os, http.client
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
import bench
from bench import *
import phase_f

PORT, MIN, LABEL = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
CTX = int(sys.argv[4]) if len(sys.argv) > 4 else 131072
KEY = open(f"{ROOT}/configs/api_key").read().strip()
_orig = http.client.HTTPConnection.request
def _req(self, method, url, body=None, headers=None, **kw):
    h = dict(headers or {}); h.setdefault("Authorization", "Bearer " + KEY)
    return _orig(self, method, url, body, h, **kw)
http.client.HTTPConnection.request = _req


class Srv(bench.Server):
    def __init__(self, port):
        self.port = port
        self.sampler = None
        self.args = []


FIELDS = ["timestamp", "label", "cycle", "kind", "ok", "prompt_tokens", "cache_n", "gen_tokens", "ttft_s", "e2e_s", "pp_tps", "tg_tps", "draft_acc", "draft_n", "notes"]
path = f"{ROOT}/results/phase_j/stability.csv"
new = not os.path.exists(path)
fh = open(path, "a", newline=""); W = csv.DictWriter(fh, fieldnames=FIELDS)
if new: W.writeheader()


def rec(cycle, kind, ok, r=None, notes=""):
    tm = (r or {}).get("timings", {}) or {}
    row = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "label": LABEL, "cycle": cycle, "kind": kind, "ok": int(ok),
           "prompt_tokens": tm.get("prompt_n", ""), "cache_n": tm.get("cache_n", ""), "gen_tokens": tm.get("predicted_n", ""),
           "ttft_s": round((r or {}).get("ttft") or 0, 3), "e2e_s": round((r or {}).get("e2e") or 0, 3),
           "pp_tps": round(tm.get("prompt_per_second", 0), 1), "tg_tps": round(tm.get("predicted_per_second", 0), 2),
           "draft_acc": tm.get("draft_n_accepted", ""), "draft_n": tm.get("draft_n", ""), "notes": notes[:160]}
    W.writerow(row); fh.flush()
    print(f"c{cycle} {kind:22s} ok={int(ok)} ttft={row['ttft_s']} e2e={row['e2e_s']} pp={row['pp_tps']} tg={row['tg_tps']} {notes[:60]}", flush=True)
    return ok


srv = Srv(PORT)
rng = random.Random(99)
t_end = time.time() + MIN * 60
cycle, fails = 0, 0
tasks = list(phase_f.TASKS)
while time.time() < t_end:
    cycle += 1
    try:
        # 1 short digits
        r = srv.chat_stream([{"role": "user", "content": "Write the integers from 1 to 120 separated by commas, nothing else."}], 600, extra={"cache_prompt": True})
        nums = [int(x) for x in re.findall(r"\d+", r["text"])]
        fails += not rec(cycle, "short_digits", nums == list(range(1, 121)), r)
        # 2 tool call
        res = phase_f.tool_test(srv)
        fails += not rec(cycle, "tool_call", res["found"], res["r"], res["text"])
        # 3 long needle ~60% ctx at random depth
        p = rng.choice((0.1, 0.5, 0.9))
        res = needle_test(srv, int(CTX * 0.6), 0.9, p, max_tokens=150, n_seq=20, extra={"cache_prompt": True})
        fails += not rec(cycle, f"needle60@{int(p*100)}", res["found"] and res["seq_ok"], res["r"], f"prompt={res['prompt_tokens']}")
        # 4 code task, executed
        res = phase_f.code_test(srv, tasks[cycle % len(tasks)])
        fails += not rec(cycle, "code_exec", res["found"], res["r"], res["text"])
        # 5 follow-up over the same long conversation (prompt-cache reuse)
        proj, code, needle = make_needle(rng)
        text, _ = build_text(srv, int(CTX * 0.25))
        base = [{"role": "user", "content": insert_at(text, 0.5, needle) + "\n=== END ==="}]
        for q in (f"Catalog tag for {proj}? Answer 'TAG: <tag>'.", f"Repeat the tag for {proj}."):
            r = srv.chat_stream(base + [{"role": "user", "content": q}], 100, extra={"cache_prompt": True})
            fails += not rec(cycle, "cache_followup", code.lower() in r["text"].lower(), r, f"cache_n={r['timings'].get('cache_n')}")
        # 6 near-full context every 4th cycle
        if cycle % 4 == 0:
            res = needle_test(srv, CTX, 0.9 + 1000.0 / CTX, rng.choice((0.1, 0.5, 0.9)), max_tokens=150, n_seq=20, extra={"cache_prompt": True})
            fails += not rec(cycle, "needle90_full", res["found"] and res["seq_ok"], res["r"], f"prompt={res['prompt_tokens']}")
    except Exception as ex:
        fails += 1
        rec(cycle, "EXCEPTION", False, None, str(ex))
        time.sleep(5)
print(f"DONE label={LABEL} cycles={cycle} failures={fails}", flush=True)
sys.exit(1 if fails else 0)
