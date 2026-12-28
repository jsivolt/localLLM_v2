#!/usr/bin/env python3
"""Phase O2/O3/O4 live matrix (resumable: a cell whose result JSON exists is skipped). Runs against the Phase O Gateway code on :8088.
Each cell is 300 s. Frame scene 'patrol' = static camera with short 3-frame events (CPU pre-filter can work), 'alt' = every frame changes (worst case, passes any filter).
usage: o2_matrix.py [main|extra]"""
import os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/results/phase_o"
SC = {"S1": "--coding 1", "S4": "--coding 1 --cameras 2", "S5": "--coding 1 --cameras 1 --printer 1", "S6": "--coding 1 --vision-loop 1", "S7": "--coding 2 --cameras 2 --printer 1 --video-every 120"}
MAIN = [  # (scenario, mode, grace, scene)
    ("S1", "agent", 20, "patrol"),
    ("S4", "agent", 20, "patrol"), ("S4", "balanced", 20, "patrol"), ("S4", "vision", 0, "patrol"),
    ("S4", "agent", 20, "alternate"), ("S4", "balanced", 20, "alternate"), ("S4", "vision", 0, "alternate"),
    ("S5", "agent", 20, "patrol"), ("S5", "balanced", 20, "patrol"),
    ("S6", "agent", 20, "patrol"), ("S6", "balanced", 20, "patrol"),
    ("S4", "balanced", 0, "patrol"),
]
DUR = 300


def cell(sc, mode, grace, scene, dur=DUR):
    tag = f"{mode}_g{grace:g}_{scene[:3]}"
    label = f"O2_{sc}"
    if os.path.exists(f"{OUT}/o_{label}_{tag}.json"):
        print("skip", label, tag, flush=True); return
    cmd = f"python3 {ROOT}/tools/o_mixed.py {label} --tag {tag} --duration {dur} --grace {grace} --mode {mode} --scene {scene} {SC[sc]} --notes O2"
    print(time.strftime("%H:%M:%S"), cmd, flush=True)
    r = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True)
    open(f"{ROOT}/logs/o2_{label}_{tag}.log", "w").write(r.stdout + r.stderr)
    print(time.strftime("%H:%M:%S"), "done rc", r.returncode, flush=True)


if __name__ == "__main__":
    for c in MAIN:
        cell(*c)
