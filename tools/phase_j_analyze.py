#!/usr/bin/env python3
"""Aggregate results/phase_j/<csv> (valid rows only): per (config, ctx) mean/min/max PP (needle rows), TG (tg_short rows),
TTFT/e2e (needle rows), VRAM, power, temperature, RSS, CPU, correctness counts.
usage: phase_j_analyze.py [csv=gpu_scaling.csv] [phase-filter]"""
import csv, sys, statistics as st
from collections import defaultdict

path = "/home/sihot/localLLM_v2/results/phase_j/" + (sys.argv[1] if len(sys.argv) > 1 else "gpu_scaling.csv")
ph = sys.argv[2] if len(sys.argv) > 2 else None
rows = [r for r in csv.DictReader(open(path)) if (not ph or r["phase"] == ph)]
g = defaultdict(list)
for r in rows:
    g[(r["config"], int(r["ctx"] or 0))].append(r)


def f(x):
    try:
        return float(x)
    except Exception:
        return None


def m(v):
    v = [x for x in v if x is not None]
    return (st.mean(v), min(v), max(v)) if v else (None, None, None)


out = {}
print(f"{'config':26s}{'ctx':>7s} n  ok  {'PP mean (min-max)':>24s} {'TG-long':>8s} {'TG-short mean (min-max)':>26s} {'TTFT':>7s} {'e2e':>7s}  {'VRAM MiB':>22s} {'Pavg/Pmax W':>12s} {'Tmax':>5s} {'RSS':>5s} cpu%")
for (cfg, ctx), rs in sorted(g.items(), key=lambda kv: (kv[0][0], kv[0][1])):
    nd = [r for r in rs if r["test"].startswith("needle")]
    tg = [r for r in rs if r["test"] == "tg_short"]
    if not nd and not tg:
        print(f"{cfg:26s}{ctx:7d}  STARTUP FAILED: {rs[0]['notes'][:80]}")
        continue
    val = lambda L: [r for r in L if r["valid"] == "1"]
    bad = len([r for r in rs if r["valid"] != "1"])
    pp = m([f(r["pp_tps"]) for r in val(nd)])
    tgl = m([f(r["tg_tps"]) for r in val(nd)])
    tgs = m([f(r["tg_tps"]) for r in val(tg)])
    ttft = m([f(r["ttft_s"]) for r in val(nd)])[0]
    e2e = m([f(r["e2e_s"]) for r in val(nd)])[0]
    vr = "/".join(str(int(max(f(r[f"vram{i}_mib"]) or 0 for r in rs))) for i in range(3))
    pw = m([f(r["pwr_total_avg_w"]) for r in val(tg)])[0]
    pmx = max([f(r["pwr_total_max_w"]) or 0 for r in rs])
    tmax = max([f(r["temp_max_c"]) or 0 for r in rs])
    rss = max([f(r["rss_gib"]) or 0 for r in rs])
    cpu = m([f(r["cpu_util"]) for r in val(nd)])[0]
    s = lambda t: f"{t[0]:.1f} ({t[1]:.0f}-{t[2]:.0f})" if t[0] is not None else "-"
    print(f"{cfg:26s}{ctx:7d}{len(rs):3d}{len(rs) - bad:4d}  {s(pp):>24s} {tgl[0] if tgl[0] is None else round(tgl[0], 1)!s:>8s} {s(tgs):>26s} "
          f"{ttft if ttft is None else round(ttft, 1)!s:>7s} {e2e if e2e is None else round(e2e, 1)!s:>7s}  {vr:>22s} {pw if pw is None else round(pw)!s:>5s}/{pmx:<6.0f} {tmax:5.0f} {rss:5.1f} {cpu if cpu is None else round(cpu, 1)!s}")
