#!/usr/bin/env python3
"""Aggregate results/phase_l/benchmark_results.csv into markdown tables. usage: l_agg.py <phase> [config-substring]"""
import csv, statistics as st, sys
from collections import defaultdict
rows = list(csv.DictReader(open("/home/sihot/localLLM_v2/results/phase_l/benchmark_results.csv")))
def f(x):
    try: return float(x)
    except Exception: return None
def mean(v):
    v = [x for x in v if x is not None]; return st.mean(v) if v else None
def sd(v):
    v = [x for x in v if x is not None]; return st.pstdev(v) if len(v) > 1 else 0.0
def fmt(x, d=1):
    return "-" if x is None else f"{x:.{d}f}"
def group(phase, cfg_sub="", keyf=None):
    g = defaultdict(list)
    for r in rows:
        if r["phase"] == phase and cfg_sub in r["config"]:
            g[keyf(r) if keyf else (r["config"], r["test"], r["res"])].append(r)
    return g
if __name__ == "__main__":
    ph = sys.argv[1]; sub = sys.argv[2] if len(sys.argv) > 2 else ""
    for k, v in sorted(group(ph, sub).items()):
        print(k, len(v), "score", fmt(mean([f(r["score"]) for r in v]), 2), "ttft", fmt(mean([f(r["ttft_s"]) for r in v]), 2), "e2e", fmt(mean([f(r["e2e_s"]) for r in v]), 2),
              "tok", fmt(mean([f(r["prompt_tokens"]) for r in v]), 0), "venc", fmt(mean([f(r["vision_encode_ms"]) for r in v]), 0))
