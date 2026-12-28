#!/usr/bin/env python3
"""Phase G: perplexity vs KV-cache type (wikitext-2, dual GPU layer split)."""
import sys
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
from bench import *

KV = {"f16": [], "q8_0": ["-ctk", "q8_0", "-ctv", "q8_0"], "q4_0": ["-ctk", "q4_0", "-ctv", "q4_0"]}
with open(f"{ROOT}/results/ppl.csv", "a") as f:
    for ctx, chunks in ((2048, 16), (8192, 6)):
        for kv, extra in KV.items():
            a = ["--device", "CUDA0,CUDA1", "--split-mode", "layer", "-ngl", "auto", "-fitt", "64", "-fa", "on", "-b", "2048",
                 "-ub", "1024", "--load-mode", "none", "-t", "6"] + extra
            p, e = run_ppl(a, f"G_{kv}_{ctx}", chunks=chunks, ctx=ctx)
            print(f"G,kv_{kv}_ctx{ctx}_chunks{chunks},{p},{e}", flush=True)
            f.write(f"G,kv_{kv}_ctx{ctx}_chunks{chunks},{p},{e}\n")
            f.flush()
