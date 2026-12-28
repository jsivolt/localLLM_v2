#!/usr/bin/env python3
"""usage: phase_j_agg.py CSV PHASE  -> per (config,ctx): mean PP / TG-long / TG-short / TTFT / power / VRAM, valid rows only"""
import csv, sys, collections, statistics as s
R = [r for r in csv.DictReader(open(f"/home/sihot/localLLM_v2/results/phase_j/{sys.argv[1]}")) if r["phase"] == sys.argv[2]]
g, t, bad = collections.defaultdict(list), collections.defaultdict(list), collections.Counter()
for r in R:
    if r["test"] == "startup":
        print("STARTUP-FAIL", r["config"], r["ctx"], r["notes"][:90]); continue
    k = (r["config"], int(r["ctx"]) // 1024)
    if r["valid"] != "1":
        bad[k] += 1; continue
    if r["test"].startswith("needle"): g[k].append(r)
    if r["test"] == "tg_short": t[k].append(float(r["tg_tps"]))
f = lambda rs, c: s.mean(float(r[c]) for r in rs)
for k in sorted(g):
    rs = g[k]
    pp = [float(r["pp_tps"]) for r in rs]
    print(f"{k[0]:18s} {k[1]:4d}K n={len(rs)} PP {s.mean(pp):6.0f} (sd {s.pstdev(pp):4.0f}) TGlong {f(rs,'tg_tps'):5.1f} TGshort {s.mean(t[k]) if t[k] else 0:5.1f} "
          f"TTFT {f(rs,'ttft_s'):5.1f} P {f(rs,'pwr_total_avg_w'):4.0f}W cpu {f(rs,'cpu_util'):4.1f} vram {[round(f(rs,'vram%d_mib'%i)) for i in range(3)]} invalid={bad[k]}")
for k, v in bad.items():
    if k not in g: print("ALL-INVALID", k, v)
