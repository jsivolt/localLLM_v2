#!/usr/bin/env python3
import sys, json
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
from bench import *

def base(dev, sm, ctx, extra=None):
    a = ["--device", dev, "--split-mode", sm, "-ngl", "auto", "-c", str(ctx), "-t", "6", "-b", "2048", "-ub", "2048",
         "--load-mode", "none", "-fa", "on"]
    return a + (extra or [])

CONFIGS = {"gpu0": ("CUDA0", "none"), "gpu1": ("CUDA1", "none"), "dual_layer": ("CUDA0,CUDA1", "layer")}

if __name__ == "__main__":
    which = sys.argv[1:] or list(CONFIGS)
    for name in which:
        dev, sm = CONFIGS[name]
        for ctx in (16384, 32768):
            tag = f"C_{name}_{ctx//1024}k"
            args = base(dev, sm, ctx)
            try:
                with Server(args, tag) as srv:
                    print(f"[{tag}] loaded in {srv.load_s:.0f}s", flush=True)
                    short_tg_test(srv, 50)  # warmup
                    for run in (1, 2, 3):
                        res = needle_test(srv, ctx, 0.9, 0.5)
                        print(fmt(log_row(srv, "C", name, run, "pp_long+needle50", ctx, res, f"load_s={srv.load_s:.0f}")), flush=True)
                        res = short_tg_test(srv, 200)
                        print(fmt(log_row(srv, "C", name, run, "tg_short", ctx, res)), flush=True)
            except Exception as ex:
                print(f"[{tag}] FAILED: {ex}", flush=True)
        ppl = run_ppl(base(dev, sm, 2048), f"C_{name}")
        print(f"[C_{name}] wikitext2 PPL (16 chunks, c=2048) = {ppl}", flush=True)
        with open(f"{ROOT}/results/ppl.csv", "a") as f:
            f.write(f"C,{name},{ppl[0]},{ppl[1]}\n")
