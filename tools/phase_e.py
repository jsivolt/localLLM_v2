#!/usr/bin/env python3
"""Phase E: staged CPU-thread / batch / host-memory screening on dual-GPU layer split (32K ctx).
usage: phase_e.py threads|batch|mem [BEST_T] [BEST_B] [BEST_UB]"""
import sys
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
from bench import *

CTX = 32768
FIT = ["-fitt", "64"]

if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "threads":
        for t in (4, 6, 8, 10, 16, 20):
            run_config("E", f"threads_{t}", std(t=t, ub=1024, extra=FIT), CTX, runs=3)
    elif stage == "batch":
        t = int(sys.argv[2])
        for b, ub in ((512, 512), (1024, 1024), (2048, 512), (2048, 1024), (2048, 2048), (4096, 1024), (4096, 2048), (4096, 4096)):
            run_config("E", f"batch_b{b}_ub{ub}", std(t=t, b=b, ub=ub, extra=FIT), CTX, runs=3)
    elif stage == "mem":
        t, b, ub = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        for name, lm, ex in (("lm_mmap", "mmap", []), ("lm_mlock", "mlock", []), ("no_host", "none", ["--no-host"]), ("poll0", "none", ["--poll", "0"])):
            run_config("E", f"mem_{name}", std(t=t, b=b, ub=ub, lm=lm, extra=FIT + ex), CTX, runs=3)
