#!/usr/bin/env python3
"""Aggregate n6_<config>.json files into markdown tables + summary json. usage: n6_aggregate.py np1_mtp2 np2_kvu_mtp2 ..."""
import json, statistics as st, sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def med(x):
    x = [v for v in x if v is not None]
    return st.median(x) if x else None


def pct(x, p):
    x = sorted(v for v in x if v is not None)
    if not x:
        return None
    k = (len(x) - 1) * p / 100; f = int(k); c = min(f + 1, len(x) - 1)
    return x[f] + (x[c] - x[f]) * (k - f)


def f(v, n=2):
    return "-" if v is None else (f"{v:.{n}f}" if isinstance(v, float) else str(v))


CODING_ROLES = {"coding", "codingA", "codingB", "c1", "c2"}


def summarize(cfg):
    runs = json.load(open(f"{ROOT}/results/phase_n/n6_{cfg}.json"))
    by = {}
    for r in runs:
        by.setdefault(r["scenario"], []).append(r)
    S = {"config": cfg, "scenarios": {}}
    solo = [o for r in by.get("solo_coding", []) for o in r["reqs"] if o["ok"]]
    base_tg, base_e2e = med([o["tg_tps"] for o in solo]), med([o["e2e_s"] for o in solo])
    S["solo_coding"] = {"tg": base_tg, "e2e": base_e2e, "ttft": med([o["ttft_s"] for o in solo]), "pp": med([o["pp_tps"] for o in solo])}
    for sc, rs in by.items():
        reqs = [o for r in rs for o in r["reqs"]]
        d = {"reps": len(rs), "n": len(reqs), "n_ok": sum(o["ok"] for o in reqs), "wall_s": med([r["wall_s"] for r in rs]), "agg_tps": med([r["agg_tps"] for r in rs]),
             "vram_peak": [max(r["gpu"]["vram_peak_mib"][i] for r in rs) for i in range(3)] if rs[0]["gpu"] else None,
             "util_avg": [round(st.mean(r["gpu"]["util_avg"][i] for r in rs), 1) for i in range(3)] if rs[0]["gpu"] else None,
             "draft_acc": med([r.get("draft_acc") for r in rs]), "roles": {}}
        for role in sorted({o["role"] for o in reqs}):
            o = [x for x in reqs if x["role"] == role]
            ok = [x for x in o if x["ok"]]
            d["roles"][role] = {"kind": o[0]["kind"], "n": len(o), "ok": len(ok), "queue": med([x["queue_s"] for x in ok]), "ttft": med([x["ttft_s"] for x in ok]), "e2e": med([x["e2e_s"] for x in ok]),
                                "tg": med([x["tg_tps"] for x in ok]), "pp": med([x["pp_tps"] for x in ok]), "prompt_n": med([x["prompt_n"] for x in ok]), "cache_n": med([x["cache_n"] for x in ok]),
                                "errors": sorted({x["error"] for x in o if x["error"]})[:2], "fails": [x["fail_text"] for x in o if x["fail_text"]][:1]}
        if sc != "solo_coding" and base_tg:
            cod = [x for x in reqs if x["role"] in CODING_ROLES and x["ok"]]
            if cod:
                d["coding_tg_drop_pct"] = round((1 - med([x["tg_tps"] for x in cod]) / base_tg) * 100, 1)
                d["coding_e2e_increase_pct"] = round((med([x["e2e_s"] for x in cod]) / base_e2e - 1) * 100, 1)
                d["coding_service_e2e_s"] = med([x["e2e_s"] - (x["queue_s"] or 0) for x in cod])
        if sc == "burst20":
            ok = [x for x in reqs if x["ok"]]
            d["latency"] = {k: {"p50": pct([x[k] for x in ok], 50), "p95": pct([x[k] for x in ok], 95), "p99": pct([x[k] for x in ok], 99)} for k in ("e2e_s", "queue_s", "ttft_s")}
            d["success_rate"] = round(100 * len(ok) / len(reqs), 1)
        S["scenarios"][sc] = d
    allreq = [o for r in runs for o in r["reqs"]]
    S["totals"] = {"requests": len(allreq), "ok": sum(o["ok"] for o in allreq), "success_pct": round(100 * sum(o["ok"] for o in allreq) / len(allreq), 2),
                   "vram_peak": [max(r["gpu"]["vram_peak_mib"][i] for r in runs if r["gpu"]) for i in range(3)]}
    return S


def md(S):
    L = [f"### {S['config']}", "", f"Total requests {S['totals']['requests']}, correct {S['totals']['ok']} ({S['totals']['success_pct']} %), VRAM peak per GPU {S['totals']['vram_peak']} MiB", "",
         "| Scenario | reps | ok/n | wall s | agg tok/s | coding TG drop | coding e2e Δ | VRAM peak MiB | GPU util avg % | draft acc |", "|---|---:|---:|---:|---:|---:|---:|---|---|---:|"]
    for sc, d in S["scenarios"].items():
        L.append(f"| {sc} | {d['reps']} | {d['n_ok']}/{d['n']} | {f(d['wall_s'])} | {f(d['agg_tps'], 1)} | {f(d.get('coding_tg_drop_pct'), 1)} % | {f(d.get('coding_e2e_increase_pct'), 1)} % | {d['vram_peak']} | {d['util_avg']} | {f(d['draft_acc'], 3)} |")
    L += ["", "| Scenario | role (kind) | ok/n | queue s | TTFT s | e2e s | TG tok/s | PP tok/s | prompt/cache tok |", "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for sc, d in S["scenarios"].items():
        for role, r in d["roles"].items():
            L.append(f"| {sc} | {role} ({r['kind']}) | {r['ok']}/{r['n']} | {f(r['queue'])} | {f(r['ttft'])} | {f(r['e2e'])} | {f(r['tg'], 1)} | {f(r['pp'], 0)} | {f(r['prompt_n'], 0)}/{f(r['cache_n'], 0)} |")
    if "burst20" in S["scenarios"] and "latency" in S["scenarios"]["burst20"]:
        l = S["scenarios"]["burst20"]["latency"]
        L += ["", f"Burst (20 short requests × 3 reps, 4 clients; success {S['scenarios']['burst20']['success_rate']} %): " + "; ".join(f"{k} p50/p95/p99 = {f(v['p50'])}/{f(v['p95'])}/{f(v['p99'])} s" for k, v in l.items())]
    return "\n".join(L)


if __name__ == "__main__":
    out = {}
    for cfg in sys.argv[1:]:
        S = summarize(cfg); out[cfg] = S; print(md(S)); print()
    json.dump(out, open(f"{ROOT}/results/phase_n/n6_summary.json", "w"), indent=1)
