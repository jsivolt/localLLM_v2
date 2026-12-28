#!/usr/bin/env python3
"""Phase G: context window x KV-cache type matrix. Real text fills >=90% of the window; needles at 10/50/90%.
usage: phase_g.py screen            (1 run per needle position, all ctx x kv)
       phase_g.py final CTX KV REPS (REPS repetitions per needle position)"""
import sys
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
from bench import *

CTXS = {"16K": 16384, "32K": 32768, "64K": 65536, "128K": 131072}
KVS = {"f16": [], "q8_0": ["-ctk", "q8_0", "-ctv", "q8_0"], "q4_0": ["-ctk", "q4_0", "-ctv", "q4_0"]}
POS = (0.1, 0.5, 0.9)


def args_for(ctx, kv, extra=None):
    return std(t=6, b=2048, ub=1024, ctx=ctx, extra=["-fitt", "64"] + KVS[kv] + (extra or []))


def run(phase_cfg, ctx_name, kv, reps, extra=None, suffix=""):
    ctx = CTXS[ctx_name]
    name = f"{ctx_name}_{kv}{suffix}"
    fill = 0.9 + 1000.0 / ctx  # prompt text >= 90% of the window after the 900-token reserve
    tag = f"G_{name}"
    args = args_for(ctx, kv, extra)
    try:
        with Server(args, tag, wait=1200) as srv:
            print(f"[{tag}] loaded in {srv.load_s:.0f}s", flush=True)
            short_tg_test(srv, 50)
            for rep in range(1, reps + 1):
                for pos in POS:
                    res = needle_test(srv, ctx, fill, pos, max_tokens=150, n_seq=20)
                    fr = res["prompt_tokens"] / ctx
                    row = log_row(srv, "G", name, rep, f"needle@{int(pos*100)}", ctx, res, f"fill={fr:.3f} {phase_cfg}")
                    print(fmt(row), f"fill={fr:.3f}", flush=True)
                res = short_tg_test(srv, 200)
                print(fmt(log_row(srv, "G", name, rep, "tg_short", ctx, res, phase_cfg)), flush=True)
    except Exception as ex:
        print(f"[{tag}] FAILED: {ex}", flush=True)
        log_fail("G", name, ctx, args, ex)


if __name__ == "__main__":
    if sys.argv[1] == "screen":
        for c in (sys.argv[2:] or list(CTXS)):
            for kv in KVS:
                run("screen", c, kv, 1)
    else:
        # optional: --mtp  -> MTP N=3 with -ub 512 (agent profile)
        mtp = "--mtp" in sys.argv
        extra = ["-ub", "512", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"] if mtp else None
        run("final" + (" mtp3_ub512" if mtp else ""), sys.argv[2], sys.argv[3], int(sys.argv[4]), extra, "_mtp3" if mtp else "")
