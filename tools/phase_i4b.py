#!/usr/bin/env python3
"""Phase I4 supplements (after the memory change); results/phase_i/llm_regression.csv, phase 'I4F' / 'I4T'.
  f     : Phase-F protocol (long_prompt, code_gen:lru_ttl executed against unit tests, 2-turn tool_call) for
          mtp_off / mtp3_ub512 (agent) / mtp3_c16k (speed) -> same configs as the original Phase F rows.
  tune  : re-tune CPU threads / micro-batch now that host bandwidth doubled (needle@50 x3 + tg_short x3, as Phase H).
usage: phase_i4b.py f | tune"""
import sys
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
import bench
from bench import *
from phase_f import code_test, tool_test

bench.CSV_PATH = f"{ROOT}/results/phase_i/llm_regression.csv"
MTP3 = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
FCFG = {
    "mtp_off": (32768, std(t=6, b=2048, ub=1024, ctx=32768, extra=["-fitt", "64"])),
    "mtp3_ub512": (32768, std(t=6, b=2048, ub=512, ctx=32768, extra=["-fitt", "64"] + MTP3)),
    "mtp3_c16k": (16384, std(t=6, b=2048, ub=1024, ctx=16384, extra=["-fitt", "64"] + MTP3)),
}


def phase_f():
    for name, (ctx, args) in FCFG.items():
        try:
            with Server(args, f"I4F_{name}") as srv:
                print(f"[I4F_{name}] loaded in {srv.load_s:.0f}s", flush=True)
                short_tg_test(srv, 50)
                for run in range(1, 4):
                    res = needle_test(srv, ctx, 0.9, 0.5, max_tokens=150, n_seq=20)
                    print(fmt(log_row(srv, "I4F", name, run, "long_prompt", ctx, res, "mem=after")), flush=True)
                    res = code_test(srv, "lru_ttl")
                    print(fmt(log_row(srv, "I4F", name, run, "code_gen:lru_ttl", ctx, res, "mem=after")), flush=True)
                    res = tool_test(srv)
                    print(fmt(log_row(srv, "I4F", name, run, "tool_call", ctx, res, "mem=after")), flush=True)
        except Exception as ex:
            print(f"[I4F_{name}] FAILED: {ex}", flush=True)
            log_fail("I4F", name, ctx, args, ex)


def tune_one(name, args, ctx, visible=None, wait=1500):
    try:
        with Server(args, f"I4T_{name}", visible=visible, wait=wait) as srv:
            print(f"[I4T_{name}] loaded in {srv.load_s:.0f}s", flush=True)
            short_tg_test(srv, 50)
            for rep in (1, 2, 3):
                res = needle_test(srv, ctx, 0.9 + 1000.0 / ctx, 0.5, max_tokens=150, n_seq=20)
                print(fmt(log_row(srv, "I4T", name, rep, "needle@50", ctx, res, "mem=after retune")), flush=True)
                res = short_tg_test(srv, 200)
                print(fmt(log_row(srv, "I4T", name, rep, "tg_short", ctx, res, "mem=after retune")), flush=True)
    except Exception as ex:
        print(f"[I4T_{name}] FAILED: {ex}", flush=True)
        log_fail("I4T", name, ctx, args, ex)


def tune():
    # single GPU (expert offload, most host-bandwidth bound): threads, micro-batch
    for t, ub in ((6, 4096), (10, 4096), (16, 4096), (6, 2048), (10, 2048)):
        a = std(dev="CUDA0", sm="none", ctx=32768, t=t, b=4096, ub=ub, extra=["-fitt", "64"])
        tune_one(f"single_t{t}_ub{ub}", a, 32768, "0")
    # dual GPU long-context profile at 128K: threads, micro-batch
    for t, ub in ((6, 1024), (10, 1024), (6, 2048), (6, 512)):
        a = std(t=t, b=2048, ub=ub, ctx=131072, extra=["-fitt", "64", "-ctk", "q4_0", "-ctv", "q4_0"])
        tune_one(f"long128k_t{t}_ub{ub}", a, 131072)


if __name__ == "__main__":
    {"f": phase_f, "tune": tune}[sys.argv[1]]()
