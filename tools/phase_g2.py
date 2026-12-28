#!/usr/bin/env python3
"""Phase G part 2: prompt-cache reuse, long multi-turn session, context overflow handling.
usage: phase_g2.py CTX KV [--mtp] [--port N]"""
import sys
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
from bench import *
import phase_g

ctx_name, kv = sys.argv[1], sys.argv[2]
mtp = "--mtp" in sys.argv
ctx = phase_g.CTXS[ctx_name]
extra = ["--cache-ram", "8192"]
if mtp:
    extra += ["-ub", "512", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
name = f"{ctx_name}_{kv}" + ("_mtp3" if mtp else "")
CACHE = {"cache_prompt": True}


def row_for(srv, test, res, notes):
    return fmt(log_row(srv, "G2", name, 1, test, ctx, res, notes))


def mk(r, found=True, ok=True, t_from=None):
    return {"r": r, "found": found, "seq_ok": ok, "t_from": t_from or time.time() - r["e2e"],
            "prompt_tokens": r["timings"].get("prompt_n", 0) + r["timings"].get("cache_n", 0), "text": r["text"][:200]}


def vram(srv):
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return [int(x) for x in out.split()]


def main():
    args = phase_g.args_for(ctx, kv, extra)
    results = {}
    with Server(args, f"G2_{name}", wait=1200) as srv:
        print(f"[{name}] loaded in {srv.load_s:.0f}s", flush=True)
        rng = random.Random(42)

        # ---- 1. prompt-cache reuse: identical ~40% ctx prefix, different final questions
        proj, code, needle = make_needle(rng)
        text, ntok = build_text(srv, int(ctx * 0.4))
        doc = insert_at(text, 0.5, needle)
        base = [{"role": "user", "content": doc + "\n\n=== END OF DOCUMENT ==="}]
        outs = []
        for i, q in enumerate([f"What is the catalog reference tag for project {proj}? Answer 'TAG: <tag>'.",
                               f"Repeat the catalog reference tag for project {proj} and then write the integers 1 to 20 separated by commas.",
                               f"Again: the tag for {proj}? Answer 'TAG: <tag>'."]):
            r = srv.chat_stream(base + [{"role": "user", "content": q}], 150, extra=CACHE)
            found = code.lower() in r["text"].lower()
            tm = r["timings"]
            print(f"cache turn{i}: ttft={r['ttft']:.2f}s prompt_n(new)={tm.get('prompt_n')} cache_n={tm.get('cache_n')} found={found}", flush=True)
            print(row_for(srv, f"cache_reuse_{i}", mk(r, found), f"new={tm.get('prompt_n')} cache_n={tm.get('cache_n')}"), flush=True)
            outs.append((r["ttft"], tm.get("prompt_n"), tm.get("cache_n"), found))
        results["cache"] = outs

        # ---- 2. long multi-turn session up to ~90% of ctx, cache on; early needle recalled periodically
        proj, code, needle = make_needle(rng)
        total = int(ctx * 0.88)
        nchunk = 11
        big, _ = build_text(srv, total)
        step = len(big) // nchunk
        chunks = [big[i * step:(i + 1) * step] for i in range(nchunk)]
        chunks[0] = needle + chunks[0]
        msgs = []
        sess = []
        v0 = vram(srv)
        for k, ch in enumerate(chunks):
            msgs.append({"role": "user", "content": f"[chunk {k}] reference material follows; reply with only 'OK {k}'.\n{ch}"})
            r = srv.chat_stream(msgs, 20, extra=CACHE)
            msgs.append({"role": "assistant", "content": r["text"].strip() or f"OK {k}"})
            tm = r["timings"]
            pt = tm.get("prompt_n", 0) + tm.get("cache_n", 0)
            print(f"session chunk{k}: total_prompt={pt} new={tm.get('prompt_n')} cache_n={tm.get('cache_n')} ttft={r['ttft']:.2f}s reply={r['text'].strip()[:20]!r}", flush=True)
            if k in (3, 7, nchunk - 1):
                msgs.append({"role": "user", "content": f"What is the catalog reference tag for project {proj}? Answer 'TAG: <tag>'."})
                rr = srv.chat_stream(msgs, 100, extra=CACHE)
                found = code.lower() in rr["text"].lower()
                msgs.append({"role": "assistant", "content": rr["text"].strip()})
                tm = rr["timings"]
                print(f"session recall@chunk{k}: total={tm.get('prompt_n', 0) + tm.get('cache_n', 0)} new={tm.get('prompt_n')} ttft={rr['ttft']:.2f}s found={found}", flush=True)
                print(row_for(srv, f"session_recall_k{k}", mk(rr, found), f"turns={len(msgs)} new={tm.get('prompt_n')} cache_n={tm.get('cache_n')}"), flush=True)
                sess.append(found)
        v1 = vram(srv)
        print(f"session VRAM before={v0} after={v1}", flush=True)
        results["session"] = (sess, v0, v1, pt)

        # ---- 3. overflow handling
        huge, _ = build_text(srv, int(ctx * 1.15))
        err = None
        try:
            srv.chat_stream([{"role": "user", "content": huge + "\n\nSummarize."}], 50, extra={"cache_prompt": False})
        except Exception as ex:
            err = str(ex)[:260]
        print(f"overflow (prompt 1.15x ctx) -> {err}", flush=True)
        results["overflow"] = err
        # prompt just fitting, generation requested beyond the remaining window
        near, nt = build_text(srv, ctx - 700)
        r = srv.chat_stream([{"role": "user", "content": near + "\n\nWrite the integers from 1 to 5000 separated by commas."}], 4000,
                            extra={"cache_prompt": False})
        tm = r["timings"]
        print(f"near-full: prompt_n={tm.get('prompt_n')} predicted_n={tm.get('predicted_n')} finish={r['finish']} (ctx={ctx})", flush=True)
        results["near_full"] = (tm.get("prompt_n"), tm.get("predicted_n"), r["finish"])
        # server must still serve normal requests
        s = short_tg_test(srv, 100)
        print(f"after overflow: short test ok={s['seq_ok']} TG={s['r']['timings'].get('predicted_per_second', 0):.1f}", flush=True)
        print(row_for(srv, "post_overflow_tg", s, "after overflow tests"), flush=True)
        results["post"] = s["seq_ok"]
        h = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
        h.request("GET", "/health")
        print("health", h.getresponse().status, flush=True)
    print("RESULTS", json.dumps(results, default=str), flush=True)


main()
