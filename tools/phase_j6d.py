#!/usr/bin/env python3
"""Phase J6d: controlled expr_eval pass-rate experiment (temperature 0.2, no cache), isolating MTP / -ub / KV type.
usage: phase_j6d.py N UB KV REPS"""
import sys
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
import phase_j
from phase_j import *
import phase_f
N, UB, KV, REPS = int(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
CTX = 131072
name = (f"mtp_n{N}" if N else "mtp_off") + f"_{KV}_ub{UB}"
args = (f"--device CUDA0,CUDA1,CUDA2 --split-mode layer -ngl auto -fitt 64 -c {CTX} -t 6 -b 2048 -ub {UB} --load-mode none -fa on "
        f"--cache-ram 8192 -lv 4").split()
if KV != "f16": args += ["-ctk", KV, "-ctv", KV]
if N: args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(N)]
with Server(args, f"J6d_{name}", visible="0,1,2", wait=1500) as srv:
    short_tg_test(srv, 50)
    for rep in range(1, REPS + 1):
        row = log_j(srv, "J6d", name, "0,1,2", rep, "code_gen:expr_eval", CTX, phase_f.code_test(srv, "expr_eval"), "mtp_benchmark.csv", f"ub={UB} kv={KV} controlled")
        print(fmtj(row), flush=True)
