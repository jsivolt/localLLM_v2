#!/usr/bin/env python3
"""Phase G: generation running into the end of the context window (16K ctx, MTP off)."""
import sys
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
from bench import *
import phase_g

ctx = 16384
with Server(phase_g.args_for(ctx, "f16", ["--cache-ram", "0"]), "G3_overflow_gen", wait=600) as srv:
    near, nt = build_text(srv, ctx - 600)
    r = srv.chat_stream([{"role": "user", "content": near + "\n\nIgnore the document. Write the integers from 1 to 5000 separated by commas, nothing else."}],
                        4000, extra={"cache_prompt": False})
    tm = r["timings"]
    print(f"prompt_n={tm.get('prompt_n')} predicted_n={tm.get('predicted_n')} finish={r['finish']} tail={r['text'][-40:]!r}", flush=True)
    s = short_tg_test(srv, 100)
    print("after: ok", s["seq_ok"], flush=True)
