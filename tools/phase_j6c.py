#!/usr/bin/env python3
"""Phase J6c: greedy (temperature 0) lossless check of MTP. Generates the 3 code tasks twice at temp 0 and stores text + unit-test result.
usage: phase_j6c.py N   -> logs/j6c_nN.json"""
import sys, json
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
import phase_j
from phase_j import *
import phase_f
N = int(sys.argv[1]); CTX = 131072
args = (f"--device CUDA0,CUDA1,CUDA2 --split-mode layer -ngl auto -fitt 64 -c {CTX} -t 6 -b 2048 -ub 512 --load-mode none -fa on "
        f"-ctk q4_0 -ctv q4_0 --cache-ram 0 -lv 4").split()
if N: args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(N)]
out = {}
with Server(args, f"J6c_{N}", visible="0,1,2", wait=1500) as srv:
    for t in phase_f.TASKS:
        prompt, test = phase_f.TASKS[t]
        for rep in (1, 2):
            r = srv.chat_stream([{"role": "user", "content": prompt + "\nKeep it under 120 lines. Reply with a single ```python code block and nothing else."}],
                                2500, temperature=0.0, extra={"chat_template_kwargs": {"enable_thinking": False}, "seed": 1})
            ok, err = phase_f.run_code(r["text"], test)
            tm = r["timings"]
            out[f"{t}#{rep}"] = {"text": r["text"], "pass": ok, "tg": tm.get("predicted_per_second"), "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted")}
            print(t, rep, ok, len(r["text"]), tm.get("draft_n"), tm.get("draft_n_accepted"), flush=True)
json.dump(out, open(f"{ROOT}/logs/j6c_n{N}.json", "w"))
