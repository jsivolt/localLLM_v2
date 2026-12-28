#!/usr/bin/env python3
"""Summarise results/benchmark_results.csv (valid rows only) into markdown tables."""
import csv, statistics as st, sys
from collections import defaultdict
CSV = "/home/sihot/localLLM_v2/results/benchmark_results.csv"

def load(phase=None):
    rows = list(csv.DictReader(open(CSV)))
    return [r for r in rows if (phase is None or r["phase"] in phase.split(","))]

def f(x):
    try: return float(x)
    except: return None

def table(phase, tests=("pp_long+needle50", "tg_short"), group=("config", "ctx"), extra_cols=True):
    rows = load(phase)
    out = []
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[g] for g in group)].append(r)
    hdr = "| " + " | ".join(group) + " | test | n valid/n | PP tok/s (mean±sd) | TG tok/s (mean±sd) | TTFT s | E2E s | VRAM0/1 MiB | GPU util % | RSS GiB | CPU % | PCIe rx/tx MB/s | draft acc |"
    out.append(hdr); out.append("|" + "---|" * (len(group) + 12))
    for k in sorted(groups, key=lambda k: tuple(str(x).zfill(6) for x in k)):
        for t in tests:
            rs = [r for r in groups[k] if r["test"] == t]
            if not rs: continue
            v = [r for r in rs if r["valid"] == "1"]
            if not v:
                out.append("| " + " | ".join(k) + f" | {t} | 0/{len(rs)} | INVALID | INVALID | | | | | | | | |"); continue
            m = lambda c: [f(r[c]) for r in v if f(r[c]) is not None]
            ms = lambda c, p=1: (f"{st.mean(m(c)):.{p}f}±{(st.stdev(m(c)) if len(m(c))>1 else 0):.{p}f}" if m(c) else "-")
            mean = lambda c, p=1: (f"{st.mean(m(c)):.{p}f}" if m(c) else "-")
            da = ""
            dn = sum(f(r["draft_n"]) or 0 for r in v); dc = sum(f(r["draft_acc"]) or 0 for r in v)
            if dn: da = f"{100*dc/dn:.0f}%"
            out.append("| " + " | ".join(k) + f" | {t} | {len(v)}/{len(rs)} | {ms('pp_tps',0)} | {ms('tg_tps',2)} | {mean('ttft_s',2)} | {mean('e2e_s',1)} | "
                       f"{mean('vram0_mib',0)}/{mean('vram1_mib',0)} | {mean('gpu0_util',0)}/{mean('gpu1_util',0)} | {mean('rss_gib',1)} | {mean('cpu_util',0)} | "
                       f"{mean('pcie_rx_mbs',0)}/{mean('pcie_tx_mbs',0)} | {da} |")
    return "\n".join(out)

if __name__ == "__main__":
    print(table(sys.argv[1] if len(sys.argv) > 1 else None))
