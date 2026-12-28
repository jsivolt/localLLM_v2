#!/usr/bin/env python3
"""Aggregate results/phase_j/mtp_benchmark.csv: per (config, ub, workload) valid/total, mean TG, PP, TTFT, e2e, draft acceptance, gen tokens."""
import csv, collections, re, sys, statistics as s
R = list(csv.DictReader(open("/home/sihot/localLLM_v2/results/phase_j/mtp_benchmark.csv")))
def wl(t):
    t = re.sub(r"@\d+", "", t); t = re.sub(r"_t\d+$", "", t); return t.split(":")[0]
g = collections.defaultdict(list)
for r in R:
    if r["test"] == "startup": print("STARTUP-FAIL", r["config"], r["notes"][:100]); continue
    ub = re.search(r"ub=(\d+)", r["notes"]); ub = ub.group(1) if ub else "?"
    g[(r["config"], ub, wl(r["test"]))].append(r)
def num(r, k):
    try: return float(r[k])
    except: return None
order = {"code_gen": 0, "code_think": 1, "long_prompt_32k": 2, "long_prompt_128k": 3, "tool_call": 4, "multiturn_cache": 5, "tg_seq": 6}
print("config ub workload  ok/n  TG  PP  TTFT  e2e  gen_tok  accept%")
for k in sorted(g, key=lambda k: (k[1], k[0], order.get(k[2], 9))):
    rs = g[k]; ok = [r for r in rs if r["valid"] == "1"]
    m = lambda c, rr=ok: (s.mean(x for x in (num(r, c) for r in rr) if x is not None) if any(num(r, c) is not None for r in rr) else float("nan"))
    dn = sum(num(r, "draft_n") or 0 for r in ok); da = sum(num(r, "draft_acc") or 0 for r in ok)
    print(f"{k[0]:9s} ub{k[1]:>4s} {k[2]:17s} {len(ok)}/{len(rs)} TG {m('tg_tps'):6.1f} PP {m('pp_tps'):7.0f} TTFT {m('ttft_s'):6.2f} e2e {m('e2e_s'):6.1f} gen {m('gen_tokens'):6.0f} acc {100*da/dn if dn else float('nan'):5.1f}%")
