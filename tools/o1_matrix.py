#!/usr/bin/env python3
"""Phase O1 grace-benchmark matrix runner (resumable: a cell whose result JSON exists is skipped).
Scenarios (all 300 s): S1 one coding agent, S2 two agents, S3 agent+1 camera, S4 agent+2 cameras, S5 agent+camera+printer, S6 agent+interactive vision.
S1/S2/S6 contain no background (P2/P3) work, so interactive_grace_s cannot influence them; they are run at the two extreme graces to demonstrate that.
usage: o1_matrix.py [phase1|repeats]"""
import json, os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/results/phase_o"
SC = {"S1": "--coding 1", "S2": "--coding 2", "S3": "--coding 1 --cameras 1", "S4": "--coding 1 --cameras 2",
      "S5": "--coding 1 --cameras 1 --printer 1", "S6": "--coding 1 --vision-loop 1"}
DUR = 300


def cell(sc, grace, rep=1, extra=""):
    tag = f"g{grace:g}" + (f"_r{rep}" if rep > 1 else "")
    label = f"O1_{sc}"
    if os.path.exists(f"{OUT}/o_{label}_{tag}.json"):
        print("skip", label, tag, flush=True); return
    cmd = f"python3 {ROOT}/tools/o_mixed.py {label} --tag {tag} --duration {DUR} --grace {grace} {SC[sc]} {extra} --notes O1"
    print(time.strftime("%H:%M:%S"), cmd, flush=True)
    r = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True)
    open(f"{ROOT}/logs/o1_{label}_{tag}.log", "w").write(r.stdout + r.stderr)
    print(time.strftime("%H:%M:%S"), "done rc", r.returncode, flush=True)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "phase1"
    if which == "phase1":
        for g in (20, 0):
            for sc in ("S1", "S2", "S6"):
                cell(sc, g)
        for g in (0, 2, 5, 10, 15, 20):
            for sc in ("S3", "S4", "S5"):
                cell(sc, g)
    else:
        spec = json.loads(sys.argv[2])       # list of [scenario, grace, rep]
        for sc, g, rep in spec:
            cell(sc, g, rep)


if __name__ == "__main__":
    main()
