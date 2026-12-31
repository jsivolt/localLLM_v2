import json, sys, numpy as np, csv, collections
f = sys.argv[1]; res = sys.argv[2] if len(sys.argv) > 2 else None
ev = [json.loads(l) for l in open(f)]
R = [e for e in ev if e["ev"] == "result"]
def pct(a, p): return round(float(np.percentile(a, p)) * 1000, 1) if len(a) else None
out = {}
for kind in ("qa", "barge_voice", "barge_manual"):
    r = [e for e in R if e["kind"] == kind]
    if not r: continue
    d = dict(n=len(r), first_audio_ok=sum(e["ok_first_audio"] for e in r))
    tt = [e["ttfa"] for e in r if e.get("ttfa") is not None]
    d["ttfa_ms_p50/p95/max"] = (pct(tt, 50), pct(tt, 95), pct(tt, 100))
    if kind == "qa": d["finished"] = sum(bool(e.get("finished")) for e in r)
    else:
        ok = [e for e in r if e.get("interrupt_ok") and e.get("stale_audio_after_cancel") == 0]
        d["interrupt_success"] = len(ok); d["resumed"] = sum(bool(e.get("resumed")) for e in r)
        il = [e["interrupt_latency"] for e in r if e.get("interrupt_latency") is not None]
        d["interrupt_ms_p50/p95/max"] = (pct(il, 50), pct(il, 95), pct(il, 100))
        rl = [e["resume_latency"] for e in r if e.get("resume_latency") is not None]
        d["resume_ms_p50/p95/max"] = (pct(rl, 50), pct(rl, 95), pct(rl, 100))
        d["reasons"] = dict(collections.Counter(e.get("interrupt_reason") for e in r))
    out[kind] = d
ch = [e["lat"] for e in ev if e["ev"] == "chunk"]
out["chunks"] = dict(n=len(ch), p50=round(np.percentile(ch, 50), 1), p95=round(np.percentile(ch, 95), 1), p99=round(np.percentile(ch, 99), 1), max=round(max(ch), 1), miss400=sum(c > 400 for c in ch))
# per state
st = collections.defaultdict(list)
for e in ev:
    if e["ev"] == "chunk": st[e["state"]].append(e["lat"])
out["by_state_p50/p95"] = {k: (round(np.percentile(v, 50), 1), round(np.percentile(v, 95), 1), len(v)) for k, v in st.items()}
out["errors"] = [e for e in ev if e["ev"] in ("error", "client_exception")]
if res:
    rows = list(csv.DictReader(open(res)))
    for g in sorted({r["gpu"] for r in rows}):
        rr = [r for r in rows if r["gpu"] == g]
        u = [float(r["util"]) for r in rr]; m = [float(r["mem_mib"]) for r in rr]
        out[f"gpu{g}"] = dict(vram_peak=max(m), vram_min=min(m), util_mean=round(np.mean(u), 1), util_p95=np.percentile(u, 95), util_max=max(u))
    c = [float(r["proc_cpu"]) for r in rows[::1]]; rs = [float(r["proc_rss_mib"]) for r in rows]
    out["proc"] = dict(cpu_mean=round(np.mean(c), 1), cpu_max=max(c), rss_peak_mib=max(rs), rss_start=rs[5], rss_end=rs[-1], sys_ram_used_peak_mib=max(float(r["sys_ram_used_mib"]) for r in rows))
print(json.dumps(out, indent=1, ensure_ascii=False))
