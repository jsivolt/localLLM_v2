#!/usr/bin/env python3
"""Summarise results/phase_o/o_*.json cells into rows (used for report tables and the consolidated benchmark_results.csv).
usage: o_summary.py [glob-prefix, e.g. o_O1_] [--csv out.csv] [--md]"""
import csv, glob, json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/results/phase_o"
COLS = ["cell", "mode", "grace_s", "scene", "coding_n", "coding_ok", "tg_tps", "pp_tps", "ttft_s", "e2e_mean_s", "e2e_p50_s", "e2e_p95_s", "e2e_p99_s", "queue_mean_s",
        "frames_submitted", "frames_skipped_cpu", "frames_analysed", "analysis_rate", "analysis_rate_candidates", "max_obs_gap_s", "dropped", "iv_n", "iv_ok", "iv_e2e_s",
        "vram_peak_mib", "gpu_util_avg", "gpu_temp_max_c", "power_avg_total_w", "cpu_pct_avg", "mem_avail_mib", "swap_used_mib", "window_s"]


def f(x, d=2):
    return None if x is None else round(x, d)


def rows(prefix="o_O1_"):
    out = []
    for p in sorted(glob.glob(f"{OUT}/{prefix}*.json")):
        if p.endswith("_samples.json"):
            continue
        d = json.load(open(p))
        a = d.get("args", {}); c = d["coding_all"]; fr = d["frames"]; r = d["resources"]; iv = d["interactive_vision"]
        sub = sum(v["submitted"] for v in fr.values()); sk = sum(v.get("skipped_cpu", 0) for v in fr.values()); an = sum(v["analysed"] for v in fr.values())
        gaps = [v["max_gap_s"] for v in fr.values() if v.get("max_gap_s") is not None]
        out.append(dict(cell=os.path.basename(p)[2:-5], mode=a.get("mode") or ("phaseN-code" if "O1_" in os.path.basename(p) else "agent"), grace_s=a.get("grace"), scene=a.get("scene") or "alternate",
                        coding_n=c["n"], coding_ok=c["ok"], tg_tps=f(c.get("tg_mean")), pp_tps=f(c.get("pp_mean"), 0), ttft_s=f(c.get("ttft_mean")), e2e_mean_s=f(c.get("e2e_mean")),
                        e2e_p50_s=f(c.get("e2e_p50")), e2e_p95_s=f(c.get("e2e_p95")), e2e_p99_s=f(c.get("e2e_p99")), queue_mean_s=f(c.get("queue_mean")),
                        frames_submitted=sub, frames_skipped_cpu=sk, frames_analysed=an, analysis_rate=f(an / sub, 3) if sub else None,
                        analysis_rate_candidates=f(an / (sub - sk), 3) if sub - sk > 0 else None, max_obs_gap_s=max(gaps) if gaps else None,
                        dropped=sum(v.get("dropped", 0) for v in fr.values()), iv_n=iv["n"], iv_ok=iv["ok"], iv_e2e_s=f(iv.get("e2e_mean")),
                        vram_peak_mib=max(r["vram_peak_mib"]), gpu_util_avg=f(sum(r["util_avg"]) / len(r["util_avg"]), 1), gpu_temp_max_c=max(r["temp_max_c"]),
                        power_avg_total_w=r.get("power_avg_total_w"), cpu_pct_avg=r.get("cpu_pct_avg"), mem_avail_mib=r.get("mem_avail_min_mib"),
                        swap_used_mib=r.get("swap_used_max_mib"), window_s=d.get("window_s")))
    return out


if __name__ == "__main__":
    prefix = next((x for x in sys.argv[1:] if not x.startswith("--")), "o_O1_")
    rs = rows(prefix)
    if "--csv" in sys.argv:
        with open(sys.argv[sys.argv.index("--csv") + 1], "w", newline="") as fh:
            w = csv.DictWriter(fh, COLS); w.writeheader(); [w.writerow(r) for r in rs]
    else:
        for r in rs:
            print(" | ".join(str(r[k]) for k in COLS[:26]))
