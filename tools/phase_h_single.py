#!/usr/bin/env python3
"""Phase H: single-GPU fallback tuning (CUDA0 only, 32K ctx, MTP off): -ub and KV type, correctness-gated."""
import sys
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
from bench import *

for ub, kv in ((4096, "f16"),):
    extra = ["-fitt", "64"] + (["-ctk", "q8_0", "-ctv", "q8_0"] if kv == "q8_0" else [])
    args = std(dev="CUDA0", sm="none", ctx=32768, t=6, b=4096, ub=ub, extra=extra)
    name = f"single_ub{ub}_{kv}"
    try:
        with Server(args, f"H_{name}", visible="0", wait=900) as srv:
            for rep in (1, 2, 3):
                res = needle_test(srv, 32768, 0.9, 0.5, max_tokens=150, n_seq=20)
                print(fmt(log_row(srv, "H", name, rep, "needle@50", 32768, res, "single_gpu tuning")), flush=True)
                res = short_tg_test(srv, 200)
                print(fmt(log_row(srv, "H", name, rep, "tg_short", 32768, res, "single_gpu tuning")), flush=True)
    except Exception as ex:
        print(name, "FAILED", ex, flush=True)
        log_fail("H", name, 32768, args, ex)
