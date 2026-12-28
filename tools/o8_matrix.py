#!/usr/bin/env python3
"""Phase O8 mixed-workload stability matrix: scenarios A-E x {agent, balanced}, 10 cells x 750 s = 125 min of continuous load (resumable).
A one coding agent | B two coding agents | C coding + interactive vision | D coding + 2 cameras | E 2 agents + 2 cameras + printer + background video (every 120 s).
Frames are SIMULATED (patrol scene: static scene with short 3-frame events) - no real camera/printer was reachable (O6/O7 BLOCKED).
usage: o8_matrix.py [GRACE]   (grace applied to both modes, default 20)"""
import os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/results/phase_o"
SC = {"A": "--coding 1", "B": "--coding 2", "C": "--coding 1 --vision-loop 1", "D": "--coding 1 --cameras 2", "E": "--coding 2 --cameras 2 --printer 1 --video-every 120"}
DUR = int(os.environ.get("O8_DUR", 750))
GRACE = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
ORDER = [("A", "agent"), ("A", "balanced"), ("B", "agent"), ("B", "balanced"), ("C", "agent"), ("C", "balanced"), ("D", "agent"), ("D", "balanced"), ("E", "agent"), ("E", "balanced")]
for sc, mode in ORDER:
    tag = f"{mode}"
    label = f"O8_{sc}"
    if os.path.exists(f"{OUT}/o_{label}_{tag}.json"):
        print("skip", label, tag, flush=True); continue
    cmd = f"python3 {ROOT}/tools/o_mixed.py {label} --tag {tag} --duration {DUR} --grace {GRACE:g} --mode {mode} --scene patrol {SC[sc]} --notes O8"
    print(time.strftime("%H:%M:%S"), cmd, flush=True)
    r = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True)
    open(f"{ROOT}/logs/o8_{label}_{tag}.log", "w").write(r.stdout + r.stderr)
    print(time.strftime("%H:%M:%S"), "done rc", r.returncode, flush=True)
