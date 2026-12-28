#!/usr/bin/env python3
"""N3/N6 live: does a camera snapshot (np=1 -> shares the only slot) evict the Coding Agent's cached context?
Measures the follow-up coding request TTFT: (a) warm baseline, (b) after a camera snapshot, with the gateway's --cache-ram behaviour."""
import glob, json, sys, time
from n_common import *

GW = "http://127.0.0.1:8088/v1"
NTOK = int(sys.argv[1]) if len(sys.argv) > 1 else 24000
label = sys.argv[2] if len(sys.argv) > 2 else "np1"
txt = ""
for f in sorted(glob.glob(f"{ROOT}/reports/**/*.md", recursive=True)):
    txt += open(f, errors="ignore").read() + "\n"
    if len(txt) > NTOK * 3.2: break
txt = txt[: int(NTOK * 3.2)]
K = {c: gw_key(c) for c in ("opencode", "camera_front", "opencode2")}
SYS = "You are a coding agent. Answer in one short sentence.\n\n<context>\n" + txt + "\n</context>"


def coding(q, client="opencode"):
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": q}]
    return chat(GW, K[client], msgs, stream=True, max_tokens=24, headers={"X-Session-Id": "coding-" + client}, thinking=False)


def cam():
    return chat(GW, K["camera_front"], [user(img_part("camera_a", 1280), "Describe the scene in 10 words.")], stream=True, max_tokens=24,
                headers={"X-Task-Kind": "event", "X-Source-Id": "cam1"})


rows = []
def rec(name, r, rep):
    t = r["timings"]; ok = r["ok"]
    rows.append({"step": name, "rep": rep, "ok": ok, "ttft_s": r["ttft_s"], "e2e_s": r["e2e_s"], "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"), "pp_tps": t.get("prompt_per_second")})
    print(rows[-1], flush=True)
    log_row("N3", f"{label}-cache-evict", name, rep, client="opencode", ok=ok, r=r, notes=f"prompt_n={t.get('prompt_n')} cache_n={t.get('cache_n')}")

for rep in (1, 2, 3):
    rec("cold_prefill", coding(f"[{rep}a] What is the first heading?"), rep)
    rec("warm_followup", coding(f"[{rep}b] What is the second heading?"), rep)
    rec("camera_snapshot", cam(), rep)
    rec("followup_after_camera", coding(f"[{rep}c] What is the third heading?"), rep)
    rec("warm_followup_again", coding(f"[{rep}d] What is the fourth heading?"), rep)
json.dump(rows, open(f"{ROOT}/results/phase_n/n3_cache_evict_{label}.json", "w"), indent=1)
