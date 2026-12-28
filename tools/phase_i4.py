#!/usr/bin/env python3
"""Phase I4: LLM regression after the memory change. Same harness, corpus, prompts, needle protocol as Phase G
(needle at 10/50/90 % of a >=90 % filled window, 3 reps, 200-number TG test). Each row is correctness-gated.
Writes results/phase_i/llm_regression.csv (the historical results/benchmark_results.csv is never touched).
usage: phase_i4.py PROFILE [PROFILE...] [--reps N] [--tag TAG]   PROFILE in single_gpu speed long_context agent
       phase_i4.py custom NAME CTXLIST 'server args ...' [--visible 0] [--reps N]"""
import json, sys
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
import bench
from bench import *

bench.CSV_PATH = f"{ROOT}/results/phase_i/llm_regression.csv"
CFG = json.load(open(f"{ROOT}/configs/optimal_config.json"))["profiles"]
CTXS = {"single_gpu": [16384, 32768], "speed": [16384], "long_context": [16384, 32768, 65536, 131072],
        "agent": [16384, 32768, 65536, 131072]}
POS = (0.1, 0.5, 0.9)


def profile_args(name):
    a = list(CFG[name]["server_args"])
    out, i = [], 0
    while i < len(a):
        if a[i] in ("-m", "--alias"):
            i += 2
            continue
        out.append(a[i])
        i += 1
    return out


def run(name, args, ctxs, reps, visible=None, tag="after", wait=1500):
    t = f"I4_{name}"
    try:
        with Server(args, t, visible=visible, wait=wait) as srv:
            print(f"[{t}] loaded in {srv.load_s:.0f}s", flush=True)
            short_tg_test(srv, 50)
            for ctx in ctxs:
                fill = 0.9 + 1000.0 / ctx
                for rep in range(1, reps + 1):
                    for pos in POS:
                        res = needle_test(srv, ctx, fill, pos, max_tokens=150, n_seq=20)
                        row = log_row(srv, "I4", name, rep, f"needle@{int(pos * 100)}", ctx, res,
                                      f"fill={res['prompt_tokens'] / ctx:.3f} mem={tag} load_s={srv.load_s:.0f}")
                        print(fmt(row), flush=True)
                    res = short_tg_test(srv, 200)
                    print(fmt(log_row(srv, "I4", name, rep, "tg_short", ctx, res, f"mem={tag}")), flush=True)
    except Exception as ex:
        print(f"[{t}] FAILED: {ex}", flush=True)
        log_fail("I4", name, ctxs[-1], args, ex)


if __name__ == "__main__":
    argv = sys.argv[1:]
    reps = int(argv[argv.index("--reps") + 1]) if "--reps" in argv else 3
    tag = argv[argv.index("--tag") + 1] if "--tag" in argv else "after"
    if argv[0] == "custom":
        name, ctxs, args = argv[1], [int(x) for x in argv[2].split(",")], argv[3].split()
        vis = argv[argv.index("--visible") + 1] if "--visible" in argv else None
        run(name, args, ctxs, reps, vis, tag)
    else:
        for p in argv:
            if p in CTXS:
                run(p, profile_args(p), CTXS[p], reps, "0" if p == "single_gpu" else None, tag)
