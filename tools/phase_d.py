#!/usr/bin/env python3
"""Phase D: multi-GPU configuration comparison (32K context, 3 repetitions each)."""
import sys
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
from bench import *

CTX = 32768
CONFIGS = {
    # name: args
    "layer_auto":        std(),
    "layer_fitt256":     std(extra=["-fitt", "256"]),
    "layer_fitt128_ub1024": std(ub=1024, extra=["-fitt", "128"]),
    "layer_fitt64_ub512":   std(ub=512, extra=["-fitt", "64"]),
    "layer_ts_1_1_all":  std(ub=1024, extra=["-ngl", "all", "-ts", "1,1", "--fit", "off"]),
    "tensor_auto":       std(sm="tensor"),
    "row_auto":          std(sm="row"),
}

if __name__ == "__main__":
    which = sys.argv[1:] or list(CONFIGS)
    for name in which:
        args = CONFIGS[name]
        # std() sets -ngl auto; "-ngl all" appended later overrides it
        run_config("D", name, args, CTX, runs=3)
