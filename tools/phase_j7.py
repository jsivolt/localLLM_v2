#!/usr/bin/env python3
"""Phase J7: context x KV-cache type on 3 GPUs. Real text fills >=90% of the window; needle at 10/50/90% x 3 reps each (9 needle requests),
plus 3 tool-call exchanges per configuration. Output: results/phase_j/context_benchmark.csv (+ tensor_allocation.csv).
usage: phase_j7.py kv [CTXLIST] [N] [KVLIST]   - KV sweep (N = MTP draft tokens, 0 = off; MTP runs use -ub UB env J7_UB, default 512)
       phase_j7.py ppl                - perplexity vs KV type (wikitext-2, 3 GPU layer split)
       phase_j7.py ext KV             - 192K / 256K experimental: 90% fill, needle at 10/50/90% (1 rep each)"""
import sys, os, time
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
import phase_j
from phase_j import *
import phase_f

CSV = "context_benchmark.csv"
KVS = {"f16": [], "q8_0": ["-ctk", "q8_0", "-ctv", "q8_0"], "q4_0": ["-ctk", "q4_0", "-ctv", "q4_0"]}
POS = (0.1, 0.5, 0.9)
D3 = "--device CUDA0,CUDA1,CUDA2 --split-mode layer -ngl auto -fitt 64 --load-mode none -fa on -t 6 -b 2048"


def config(ctx, kv, N, ub):
    a = D3.split() + ["-ub", str(ub), "-c", str(ctx), "-lv", "4"] + KVS[kv]
    if N:
        a += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(N)]
    return a


def kv_run(ctx, kv, N, ub, reps=3, nm_suffix=""):
    name = f"{ctx // 1024}k_{kv}" + (f"_mtp{N}" if N else "") + nm_suffix
    args = config(ctx, kv, N, ub)
    fill = 0.9 + 1000.0 / ctx
    tag = f"J7_{name}"
    gpus = "0,1,2"
    try:
        with Server(args, tag, visible=gpus, wait=1500) as srv:
            print(f"[{tag}] loaded in {srv.load_s:.0f}s", flush=True)
            arow = log_alloc(srv, "J7", name, gpus, ctx, gpu_free())
            print(f"alloc nonple_host={arow['nonple_on_host_mib']} kv_total={arow['kv_total_mib']} free={arow['gpu_free_after_load_mib']}", flush=True)
            short_tg_test(srv, 50)
            t0 = time.time()
            for rep in range(1, reps + 1):
                for p in POS:
                    res = needle_test(srv, ctx, fill, p, max_tokens=150, n_seq=20)
                    row = log_j(srv, "J7", name, gpus, rep, f"needle@{int(p * 100)}", ctx, res, CSV, f"fill={res['prompt_tokens'] / ctx:.3f} ub={ub}")
                    print(fmtj(row), f"fill={res['prompt_tokens'] / ctx:.3f}", flush=True)
                print(fmtj(log_j(srv, "J7", name, gpus, rep, "tg_short", ctx, short_tg_test(srv, 200), CSV, f"ub={ub}")), flush=True)
                print(fmtj(log_j(srv, "J7", name, gpus, rep, "tool_call", ctx, phase_f.tool_test(srv), CSV, f"ub={ub}")), flush=True)
            log_power(srv, f"J7:{name}", t0)
    except Exception as ex:
        print(f"[{tag}] FAILED: {ex}", flush=True)
        import csv as _c
        fr = {k: "" for k in FIELDS}
        fr.update({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "phase": "J7", "config": name, "gpus": gpus, "test": "startup", "ctx": ctx,
                   "correct": 0, "valid": 0, "notes": f"FAILED: {str(ex)[:200]}", "args": " ".join(args)})
        path = f"{RES}/{CSV}"
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = _c.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(fr)


st = sys.argv[1]
if st == "kv":
    ctxs = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "16384,32768,65536,131072").split(",")]
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    ub = os.environ.get("J7_UB", "512" if N else "1024")
    kvs = sys.argv[4].split(",") if len(sys.argv) > 4 else list(KVS)
    for ctx in ctxs:
        for kv in kvs:
            kv_run(ctx, kv, N, ub, nm_suffix=f"_ub{ub}" if os.environ.get("J7_UB") else "")
elif st == "ppl":
    with open(f"{RES}/ppl.csv", "a") as f:
        if f.tell() == 0:
            f.write("phase,config,ppl,stderr\n")
        for ctx, chunks in ((2048, 16), (8192, 6)):
            for kv, extra in KVS.items():
                a = D3.split() + ["-ub", "1024"] + extra
                p, e = run_ppl(a, f"J7_{kv}_{ctx}", chunks=chunks, ctx=ctx, visible="0,1,2")
                print(f"J7,kv_{kv}_ctx{ctx}_chunks{chunks},{p},{e}", flush=True)
                f.write(f"J7,kv_{kv}_ctx{ctx}_chunks{chunks},{p},{e}\n")
                f.flush()
elif st == "ext":
    kv = sys.argv[2]
    for ctx in (196608, 262144):
        name = f"{ctx // 1024}k_{kv}_ext"
        args = config(ctx, kv, 0, 1024)
        fill = 0.9 + 1000.0 / ctx
        tag = f"J7_{name}"
        try:
            with Server(args, tag, visible="0,1,2", wait=1500) as srv:
                arow = log_alloc(srv, "J7", name, "0,1,2", ctx, gpu_free())
                print(f"[{tag}] loaded; nonple_host={arow['nonple_on_host_mib']} free={arow['gpu_free_after_load_mib']}", flush=True)
                short_tg_test(srv, 50)
                for rep, p in enumerate(POS, 1):
                    res = needle_test(srv, ctx, fill, p, max_tokens=150, n_seq=20)
                    print(fmtj(log_j(srv, "J7", name, "0,1,2", rep, f"needle@{int(p * 100)}", ctx, res, CSV, f"fill={res['prompt_tokens'] / ctx:.3f} EXPERIMENTAL")), flush=True)
                print(fmtj(log_j(srv, "J7", name, "0,1,2", 1, "tg_short", ctx, short_tg_test(srv, 200), CSV, "EXPERIMENTAL")), flush=True)
                print(fmtj(log_j(srv, "J7", name, "0,1,2", 1, "tool_call", ctx, phase_f.tool_test(srv), CSV, "EXPERIMENTAL")), flush=True)
        except Exception as ex:
            print(f"[{tag}] FAILED: {ex}", flush=True)
