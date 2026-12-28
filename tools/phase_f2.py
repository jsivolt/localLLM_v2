#!/usr/bin/env python3
"""Phase F (cont.): can the MTP prefill penalty be recovered by VRAM tuning? long_prompt + code_gen + tool_call only."""
import sys
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
from bench import *
from phase_f import code_test, tool_test, TASKS

MTP3 = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
CONFIGS = {
    "mtp3_ub512":        std(t=6, b=2048, ub=512, ctx=32768, extra=["-fitt", "64"] + MTP3),
    "mtp3_dub256":       std(t=6, b=2048, ub=1024, ctx=32768, extra=["-fitt", "64"] + MTP3 + ["--spec-draft-n-ubatch", "256"]),
    "mtp3_ub768":        std(t=6, b=2048, ub=768, ctx=32768, extra=["-fitt", "64"] + MTP3),
    "mtp3_c16k":         std(t=6, b=2048, ub=1024, ctx=16384, extra=["-fitt", "64"] + MTP3),
}
CTXS = {"mtp3_c16k": 16384}

if __name__ == "__main__":
    for name in (sys.argv[1:] or list(CONFIGS)):
        ctx = CTXS.get(name, 32768)
        try:
            with Server(CONFIGS[name], f"F2_{name}") as srv:
                print(f"[F2_{name}] loaded in {srv.load_s:.0f}s", flush=True)
                short_tg_test(srv, 50)
                for run in range(1, 4):
                    res = needle_test(srv, ctx, 0.9, 0.5, max_tokens=150, n_seq=20)
                    print(fmt(log_row(srv, "F", name, run, "long_prompt", ctx, res)), flush=True)
                    res = code_test(srv, "lru_ttl")
                    print(fmt(log_row(srv, "F", name, run, "code_gen:lru_ttl", ctx, res)), flush=True)
                    res = tool_test(srv)
                    print(fmt(log_row(srv, "F", name, run, "tool_call", ctx, res)), flush=True)
        except Exception as ex:
            print(f"[F2_{name}] FAILED: {ex}", flush=True)
            log_fail("F", name, ctx, CONFIGS[name], ex)
