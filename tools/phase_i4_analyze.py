#!/usr/bin/env python3
"""Phase I4 analysis: after-memory-change rows (results/phase_i/llm_regression.csv) vs the original rows
(results/benchmark_results.csv, read-only). Prints markdown tables."""
import csv, statistics as st, collections, sys
ROOT = "/home/sihot/localLLM_v2"
old = list(csv.DictReader(open(f"{ROOT}/results/benchmark_results.csv")))
new = list(csv.DictReader(open(f"{ROOT}/results/phase_i/llm_regression.csv")))


def f(x):
    try:
        return float(x)
    except Exception:
        return None


def agg(rows, col):
    v = [f(r[col]) for r in rows if f(r[col]) is not None]
    if not v:
        return None, None
    return st.mean(v), (st.pstdev(v) if len(v) > 1 else 0.0)


def fm(m, s=None, d=1):
    if m is None:
        return "–"
    return f"{m:.{d}f}" + (f" ± {s:.{d}f}" if s is not None and s > 0 else "")


def sel(rows, phase, cfg, ctx=None, tests=None):
    return [r for r in rows if r["phase"] == phase and r["config"] == cfg and r["valid"] == "1"
            and (ctx is None or r["ctx"] == str(ctx)) and (tests is None or any(r["test"].startswith(t) for t in tests))]


def ratio(a, b):
    return "–" if not a or not b else f"{(a / b - 1) * 100:+.0f} %"


PROFS = ("single_gpu", "speed", "long_context", "lc_perctx_16K", "lc_perctx_32K", "lc_perctx_64K", "agent")
# profile -> list of (ctx, baseline selector)
BASE = {
    "single_gpu": {32768: ("H", "single_ub4096_f16", ["needle"], ["tg_short"]),
                   16384: ("C", "gpu0", ["pp_long"], ["tg_short"])},
    "long_context": {c: ("G", f"{n}_q4_0", ["needle"], ["tg_short"]) for c, n in
                     ((16384, "16K"), (32768, "32K"), (65536, "64K"), (131072, "128K"))},
    "agent": {131072: ("G", "128K_q4_0_mtp3", ["needle"], ["tg_short"])},
    "lc_perctx_16K": {16384: ("G", "16K_q4_0", ["needle"], ["tg_short"])},
    "lc_perctx_32K": {32768: ("G", "32K_q4_0", ["needle"], ["tg_short"])},
    "lc_perctx_64K": {65536: ("G", "64K_q4_0", ["needle"], ["tg_short"])},
}


def main_tables():
    print("| Profile | Ctx | n valid / n | PP after (tok/s) | PP before | Δ | TG after (long prompt) | TG before | Δ | TG short after | TG short before | Δ | TTFT s after | TTFT before | e2e s | VRAM MiB (GPU0/GPU1) | Host RSS GiB | CPU % | PCIe RX MB/s | MTP accept |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|")
    for prof in PROFS:
        ctxs = sorted({int(r["ctx"]) for r in new if r["phase"] == "I4" and r["config"] == prof})
        for c in ctxs:
            rows_all = [r for r in new if r["phase"] == "I4" and r["config"] == prof and r["ctx"] == str(c)]
            nd = [r for r in rows_all if r["test"].startswith("needle")]
            ts = [r for r in rows_all if r["test"] == "tg_short"]
            nv = sum(r["valid"] == "1" for r in rows_all)
            pp, pps = agg(nd, "pp_tps"); tg, tgs = agg(nd, "tg_tps"); tgsh, tgshs = agg(ts, "tg_tps")
            tt, tts = agg(nd, "ttft_s"); e2, _ = agg(nd, "e2e_s")
            v0, _ = agg(rows_all, "vram0_mib"); v1, _ = agg(rows_all, "vram1_mib")
            rss, _ = agg(rows_all, "rss_gib"); cpu, _ = agg(nd, "cpu_util"); rx, _ = agg(nd, "pcie_rx_mbs")
            da = sum(f(r["draft_acc"]) or 0 for r in nd); dn = sum(f(r["draft_n"]) or 0 for r in nd)
            acc = f"{100 * da / dn:.0f} %" if dn else "–"
            b = BASE.get(prof, {}).get(c)
            bpp = btg = btsh = btt = None
            if b:
                ph, cfg, nt, st_ = b
                bn = sel(old, ph, cfg, c, nt); bs = sel(old, ph, cfg, c, st_)
                bpp = agg(bn, "pp_tps")[0]; btg = agg(bn, "tg_tps")[0]; btsh = agg(bs, "tg_tps")[0]; btt = agg(bn, "ttft_s")[0]
            print(f"| {prof} | {c // 1024}K | {nv}/{len(rows_all)} | {fm(pp, pps, 0)} | {fm(bpp, None, 0)} | {ratio(pp, bpp)} | "
                  f"{fm(tg, tgs)} | {fm(btg)} | {ratio(tg, btg)} | {fm(tgsh, tgshs)} | {fm(btsh)} | {ratio(tgsh, btsh)} | "
                  f"{fm(tt, tts)} | {fm(btt)} | {fm(e2)} | {v0 and int(v0)}/{v1 and int(v1) if v1 else '–'} | {fm(rss, None, 1)} | {fm(cpu, None, 0)} | {fm(rx, None, 0)} | {acc} |")


def f_tables():
    print("\n| Config (Phase-F protocol) | Test | n valid / n | PP after | PP before | Δ | TG after | TG before | Δ | TTFT s after | e2e s after | draft accept after | draft accept before |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for cfg in ("mtp_off", "mtp3_ub512", "mtp3_c16k"):
        for test in ("long_prompt", "code_gen:lru_ttl", "tool_call"):
            a_all = [r for r in new if r["phase"] == "I4F" and r["config"] == cfg and r["test"] == test]
            if not a_all:
                continue
            a = [r for r in a_all if r["valid"] == "1"]
            b = sel(old, "F", cfg, None, [test])
            b = [r for r in b if r["test"] == test]
            def acc(rows):
                dn = sum(f(r["draft_n"]) or 0 for r in rows); da = sum(f(r["draft_acc"]) or 0 for r in rows)
                return f"{100 * da / dn:.0f} %" if dn else "–"
            ppa, pps = agg(a, "pp_tps"); tga, tgs = agg(a, "tg_tps"); ppb = agg(b, "pp_tps")[0]; tgb = agg(b, "tg_tps")[0]
            tt, _ = agg(a, "ttft_s"); e2, _ = agg(a, "e2e_s")
            print(f"| {cfg} | {test} | {len(a)}/{len(a_all)} | {fm(ppa, None, 0)} | {fm(ppb, None, 0)} | {ratio(ppa, ppb)} | {fm(tga, tgs)} | {fm(tgb)} | {ratio(tga, tgb)} | {fm(tt, None, 2)} | {fm(e2, None, 1)} | {acc(a)} | {acc(b)} |")


def tune_tables():
    cfgs = []
    for r in new:
        if r["phase"] == "I4T" and r["config"] not in cfgs:
            cfgs.append(r["config"])
    if not cfgs:
        return
    print("\n| Retune config | n valid / n | PP (tok/s) | TG long (tok/s) | TG short (tok/s) | TTFT s | VRAM MiB | Host RSS GiB | CPU % |")
    print("|---|---|---:|---:|---:|---:|---|---:|---:|")
    for c in cfgs:
        rows = [r for r in new if r["phase"] == "I4T" and r["config"] == c]
        nd = [r for r in rows if r["test"].startswith("needle") and r["valid"] == "1"]
        ts = [r for r in rows if r["test"] == "tg_short" and r["valid"] == "1"]
        nv = sum(r["valid"] == "1" for r in rows)
        pp, pps = agg(nd, "pp_tps"); tg, tgs = agg(nd, "tg_tps"); tsh, _ = agg(ts, "tg_tps"); tt, _ = agg(nd, "ttft_s")
        v0, _ = agg(rows, "vram0_mib"); v1, _ = agg(rows, "vram1_mib"); rss, _ = agg(rows, "rss_gib"); cpu, _ = agg(nd, "cpu_util")
        print(f"| {c} | {nv}/{len(rows)} | {fm(pp, pps, 0)} | {fm(tg, tgs)} | {fm(tsh)} | {fm(tt, None, 1)} | {v0 and int(v0)}/{int(v1) if v1 else '–'} | {fm(rss, None, 1)} | {fm(cpu, None, 0)} |")


def needles():
    print("\n| Profile | Ctx | needle@10 | needle@50 | needle@90 |")
    print("|---|---:|---|---|---|")
    for prof in PROFS:
        for c in sorted({int(r["ctx"]) for r in new if r["phase"] == "I4" and r["config"] == prof}):
            cells = []
            for p in (10, 50, 90):
                rr = [r for r in new if r["phase"] == "I4" and r["config"] == prof and r["ctx"] == str(c) and r["test"] == f"needle@{p}"]
                cells.append(f"{sum(r['correct'] == '1' for r in rr)}/{len(rr)}")
            print(f"| {prof} | {c // 1024}K | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main_tables(); needles(); f_tables(); tune_tables()
