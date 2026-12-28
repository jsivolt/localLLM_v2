#!/usr/bin/env python3
"""Phase D (cont.): tensor-split attempts (no auto-fit support) and extra layer-split full-offload variants."""
import sys
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
from bench import *

CONFIGS = {
    "tensor_ub512":        (std(sm="tensor", ub=512, extra=["-ngl", "all", "--fit", "off"]), 32768),
    "tensor_ub256_c8k":    (std(sm="tensor", ub=256, ctx=8192, extra=["-ngl", "all", "--fit", "off"]), 8192),
    "tensor_ub512_q8":     (std(sm="tensor", ub=512, extra=["-ngl", "all", "--fit", "off", "-ctk", "q8_0", "-ctv", "q8_0"]), 32768),
    "layer_fitt64_ub1024": (std(ub=1024, extra=["-fitt", "64"]), 32768),
    "layer_fitt32_ub1024": (std(ub=1024, extra=["-fitt", "32"]), 32768),
    # re-run with benign needle wording (earlier needle triggered model refusals)
    "layer_ub1024_c8k":    (std(ub=1024, ctx=8192, extra=["-fitt", "64"]), 8192),
    "tensor_ub256_c8k_n":  (std(sm="tensor", ub=256, ctx=8192, extra=["-ngl", "all", "--fit", "off"]), 8192),
    "tensor_ub512_c8k_n":  (std(sm="tensor", ub=512, ctx=8192, extra=["-ngl", "all", "--fit", "off"]), 8192),
    "tensor_ub256_c16k_n": (std(sm="tensor", ub=256, ctx=16384, extra=["-ngl", "all", "--fit", "off"]), 16384),
}

if __name__ == "__main__":
    which = sys.argv[1:] or list(CONFIGS)
    for name in which:
        args, ctx = CONFIGS[name]
        run_config("D", name, args, ctx, runs=3)
