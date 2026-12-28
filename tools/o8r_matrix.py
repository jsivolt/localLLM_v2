#!/usr/bin/env python3
"""Phase O8 re-validation with the fixed harness corpus (Phase O reports excluded): 5 cells x 300 s, same scenarios as O8. Resumable.
usage: o8r_matrix.py [DURATION]"""
import os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/results/phase_o"
SC = {"A": "--coding 1", "B": "--coding 2", "D": "--coding 1 --cameras 2", "E": "--coding 2 --cameras 2 --printer 1 --video-every 120"}
DUR = int(sys.argv[1]) if len(sys.argv) > 1 else 300
for sc, mode in [("A", "agent"), ("B", "balanced"), ("D", "balanced"), ("E", "agent"), ("E", "balanced")]:
    label, tag = f"O8R_{sc}", mode
    if os.path.exists(f"{OUT}/o_{label}_{tag}.json"):
        print("skip", label, tag, flush=True); continue
    cmd = f"python3 {ROOT}/tools/o_mixed.py {label} --tag {tag} --duration {DUR} --grace 20 --mode {mode} --scene patrol {SC[sc]} --notes O8R"
    print(time.strftime("%H:%M:%S"), cmd, flush=True)
    r = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True)
    open(f"{ROOT}/logs/o8r_{label}_{tag}.log", "w").write(r.stdout + r.stderr)
    print(time.strftime("%H:%M:%S"), "done rc", r.returncode, flush=True)
