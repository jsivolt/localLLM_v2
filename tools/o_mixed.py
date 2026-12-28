#!/usr/bin/env python3
"""Phase O mixed-workload driver (through the Inference Gateway on 8088 against the single unified llama-server on 8091).
Builds on the Phase N9 workload threads (tools/n9_mixed.py) and adds what Phase O needs: latency P50/P95/P99, PP/TG, camera
submitted / analysed / dropped / skipped counts, maximum observation gap per source, CPU utilisation, GPU telemetry and a scheduler-mode switch.

usage: o_mixed.py LABEL --duration S [--coding N] [--cameras N] [--camera-interval S] [--printer 0|1] [--printer-interval S] [--video-every S]
                  [--vision-loop 0|1] [--grace S] [--mode agent|balanced|vision] [--tag T] [--outdir DIR]
Prompts, model answers and images are never written to disk (only the cross-session leak scan keeps them in memory)."""
import argparse, csv, json, os, statistics as st, subprocess, sys, threading, time
import requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import n9_mixed as n9
from n9_mixed import (H, Shared, coding_agent, camera_loop, printer_loop, interactive_vision_loop, video_loop, frame_collector, leak_scan,
                      CODING_CLIENTS, CAMERA_CLIENTS, read_pid, proc_rss_mb, meminfo, mean, pct, resource_summary)
from n_common import ROOT, vram_mib

GWR = n9.GWR
OUT = f"{ROOT}/results/phase_o"
CSV_COLS = ["timestamp", "label", "mode", "grace_s", "duration_s", "coding_clients", "coding_n", "coding_ok", "pp_tps", "tg_tps", "ttft_mean_s", "e2e_mean_s", "e2e_p50_s", "e2e_p95_s",
            "e2e_p99_s", "queue_mean_s", "queue_p95_s", "cam_submitted", "cam_analysed", "cam_dropped", "cam_skipped_cpu", "cam_analysis_rate", "cam_max_gap_s",
            "interactive_n", "interactive_ok", "video_n", "video_ok", "gpu_util_avg", "vram_peak_mib", "temp_max_c", "power_avg_total_w", "cpu_pct_avg", "mem_avail_min_mib", "leaks", "notes"]


def cpu_times():
    f = open("/proc/stat").readline().split()[1:]
    v = [int(x) for x in f]
    return sum(v[:8]), v[3] + v[4]          # total, idle+iowait


def proc_cpu(pid):
    try:
        s = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
        return int(s[11]) + int(s[12])
    except Exception:
        return None


def sampler(S, every=5.0):
    gpid, bpid = read_pid("gateway.pid") or read_pid("gateway_o1.pid"), read_pid("unified.pid")
    hz = os.sysconf("SC_CLK_TCK")
    ptot, pidle = cpu_times(); pb, pg, pt = proc_cpu(bpid), proc_cpu(gpid), time.time()
    while not S.stop.wait(every):
        try:
            o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw,clocks.sm", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=8).stdout.strip().splitlines()
            g = [[float(x) for x in l.split(",")] for l in o]
            stt = requests.get(GWR + "/api/status", headers=H("admin"), timeout=5).json()
            q = requests.get(GWR + "/api/queue", headers=H("admin"), timeout=5).json()
            per = {}
            for t in q["queued"]:
                if t.get("source"):
                    k = f'{t["client"]}/{t["source"]}'; per[k] = per.get(k, 0) + 1
            tot, idle = cpu_times(); now = time.time()
            cpu = 100.0 * (1 - (idle - pidle) / max(1, tot - ptot)); ptot, pidle = tot, idle
            nb, ng = proc_cpu(bpid), proc_cpu(gpid)
            be_cpu = 100.0 * (nb - pb) / hz / (now - pt) if nb is not None and pb is not None else None
            gw_cpu = 100.0 * (ng - pg) / hz / (now - pt) if ng is not None and pg is not None else None
            pb, pg, pt = nb, ng, now
            mi = meminfo()
            conds = [c["condition"] + ":" + c["severity"] for c in stt["resources"]["conditions"]]
            S.samples.append(dict(t=now, gpu=g, qlen=q["queue_length"], running=len(q["running"]), per_source_max=max(per.values()) if per else 0, conds=conds,
                                  healthy=stt["backends"][0]["healthy"], gw_rss=proc_rss_mb(gpid), be_rss=proc_rss_mb(bpid), mem_avail=mi.get("MemAvailable"),
                                  swap_used=mi.get("SwapTotal", 0) - mi.get("SwapFree", 0), cpu_load=os.getloadavg()[0], cpu_pct=round(cpu, 1),
                                  be_cpu_pct=round(be_cpu, 1) if be_cpu is not None else None, gw_cpu_pct=round(gw_cpu, 1) if gw_cpu is not None else None))
        except Exception:
            pass


# ------------------------------------------------------------------ summaries
def coding_summary(rows):
    ok = [r for r in rows if r["ok"]]
    f = lambda k: [r[k] for r in ok]
    return dict(n=len(rows), ok=len(ok), ttft_mean=mean(f("ttft")), ttft_p95=pct(f("ttft"), 95), e2e_mean=mean(f("e2e")), e2e_p50=pct(f("e2e"), 50), e2e_p95=pct(f("e2e"), 95),
                e2e_p99=pct(f("e2e"), 99), tg_mean=mean(f("tg")), pp_mean=mean(f("pp")), queue_mean=mean(f("queue")), queue_p95=pct(f("queue"), 95),
                cache_hit_turns=sum(1 for r in ok if (r["cache_n"] or 0) > 1000), turn1_ttft_mean=mean([r["ttft"] for r in ok if r["turn"] == 1]),
                later_ttft_mean=mean([r["ttft"] for r in ok if r["turn"] > 1]), draft_acc=mean(f("draft_acc")))


def is_correct(f, r):
    if not isinstance(r, dict) or r.get("parse_error"):
        return False
    if f["kind"] == "camera":
        return r.get("person_present") is True
    return r.get("anomaly") == (f["img"] != "printer_good")


def frame_stats(frames, t0, t1):
    """Per-client frame accounting + observation gaps. 'analysed' = the model produced a schema-valid answer. Gap = time between successive analysis
    completions of one source, including the lead-in from the window start and the tail to the window end (the full window if nothing was analysed)."""
    out = {}
    for f in frames:
        o = out.setdefault(f["client"], dict(submitted=0, skipped_cpu=0, rejected={}, analysed=0, correct=0, wrong=0, parse_error=0, superseded=0, expired=0, other_dropped=0, unresolved=0, _done=[], _qw=[], _lat=[]))
        o["submitted"] += 1
        bi = o.setdefault("by_img", {}).setdefault(f["img"], dict(submitted=0, analysed=0, skipped_cpu=0, lat=[]))
        bi["submitted"] += 1
        if f["http"] not in (200, 202):
            k = f.get("err") or str(f["http"]); o["rejected"][k] = o["rejected"].get(k, 0) + 1; continue
        if f.get("status") == "skipped":
            o["skipped_cpu"] += 1; bi["skipped_cpu"] += 1; continue
        fin = f.get("final")
        if not fin:
            o["unresolved"] += 1; continue
        s = fin["state"]
        if s == "done":
            r = fin.get("result")
            if isinstance(r, dict) and not r.get("parse_error"):
                o["analysed"] += 1; o["correct" if is_correct(f, r) else "wrong"] += 1
                qw, ex = fin.get("queue_wait_s") or 0, fin.get("exec_s") or 0
                o["_done"].append(f["t"] + qw + ex); o["_qw"].append(qw); o["_lat"].append(qw + ex)
                bi["analysed"] += 1; bi["lat"].append(qw + ex)
            else:
                o["parse_error"] += 1
        elif s == "cancelled" and fin.get("cancel_reason") == "superseded":
            o["superseded"] += 1
        elif s == "expired":
            o["expired"] += 1
        else:
            o["other_dropped"] += 1
    for o in out.values():
        d = sorted(o.pop("_done"))
        pts = [t0] + [x for x in d if t0 <= x <= t1] + [t1]
        gaps = [b - a for a, b in zip(pts, pts[1:])]
        o["max_gap_s"] = round(max(gaps), 1)
        o["max_gap_internal_s"] = round(max([b - a for a, b in zip(d, d[1:])], default=0), 1) if len(d) >= 2 else None
        o["dropped"] = o["superseded"] + o["expired"] + o["other_dropped"] + sum(o["rejected"].values())
        o["analysis_rate"] = round(o["analysed"] / o["submitted"], 3) if o["submitted"] else None
        o["queue_wait_mean_s"] = mean(o.pop("_qw")); o["latency_mean_s"] = mean(o.pop("_lat"))
        o["analysis_rate_candidates"] = round(o["analysed"] / (o["submitted"] - o["skipped_cpu"]), 3) if o["submitted"] > o["skipped_cpu"] else None
        for bi in o.get("by_img", {}).values():
            l = bi.pop("lat"); bi["lat_mean_s"] = mean(l); bi["lat_max_s"] = round(max(l), 1) if l else None
    return out


def res_extra(S):
    sm = S.samples
    if not sm:
        return {}
    cp = [s["cpu_pct"] for s in sm if s.get("cpu_pct") is not None]
    return dict(cpu_pct_avg=round(st.mean(cp), 1) if cp else None, cpu_pct_max=max(cp) if cp else None,
                backend_cpu_pct_avg=mean([s.get("be_cpu_pct") for s in sm]), gateway_cpu_pct_avg=mean([s.get("gw_cpu_pct") for s in sm]),
                mem_avail_min_mib=min(s["mem_avail"] for s in sm if s["mem_avail"] is not None), swap_used_max_mib=max((s.get("swap_used") or 0) for s in sm))


def set_params(**kw):
    r = requests.patch(GWR + "/api/admin/params", headers=H("admin"), json=kw, timeout=5)
    return r.status_code, r.text[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--duration", type=float, default=300); ap.add_argument("--coding", type=int, default=0); ap.add_argument("--cameras", type=int, default=0)
    ap.add_argument("--camera-interval", type=float, default=5.0); ap.add_argument("--printer", type=int, default=0); ap.add_argument("--printer-interval", type=float, default=15.0)
    ap.add_argument("--video-every", type=float, default=0); ap.add_argument("--vision-loop", type=int, default=0)
    ap.add_argument("--grace", type=float); ap.add_argument("--mode"); ap.add_argument("--think-gap", type=float, default=3.0)
    ap.add_argument("--scene", default="alternate", choices=["alternate", "patrol"]); ap.add_argument("--tag", default=""); ap.add_argument("--outdir", default=OUT); ap.add_argument("--notes", default="")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    tag = a.label + (("_" + a.tag) if a.tag else "")
    status0 = requests.get(GWR + "/api/status", headers=H("admin"), timeout=5).json()
    assert status0["backends"][0]["healthy"], "backend not healthy"
    cfg0 = requests.get(GWR + "/api/config", headers=H("admin"), timeout=5).json()["scheduler"]
    changes = {}
    if a.grace is not None:
        changes["interactive_grace_s"] = a.grace
    if a.mode:
        changes["mode"] = a.mode
    if changes:
        code, body = set_params(**changes)
        assert code == 200, f"params rejected: {code} {body}"
    S = Shared(); S.stop_deadline = 1e18; S.scene = a.scene
    vram0 = vram_mib()
    m0 = requests.get(GWR + "/api/metrics?window_s=86400", headers=H("admin"), timeout=5).json()
    ths = [threading.Thread(target=sampler, args=(S,), daemon=True)]
    for i in range(a.coding):
        ths.append(threading.Thread(target=coding_agent, args=(S, CODING_CLIENTS[i], f"agent{i + 1}", 6, a.think_gap), daemon=True))
    for i in range(a.cameras):
        ths.append(threading.Thread(target=camera_loop, args=(S, CAMERA_CLIENTS[i], a.camera_interval), daemon=True))
    if a.printer:
        ths.append(threading.Thread(target=printer_loop, args=(S, a.printer_interval), daemon=True))
    if a.vision_loop:
        ths.append(threading.Thread(target=interactive_vision_loop, args=(S,), daemon=True))
    if a.video_every:
        ths.append(threading.Thread(target=video_loop, args=(S, a.video_every), daemon=True))
    coll = threading.Thread(target=frame_collector, args=(S,), daemon=True)
    t_start = time.time()
    print(f"[O {tag}] start {time.strftime('%H:%M:%S')} {vars(a)}", flush=True)
    for t in ths:
        t.start()
    coll.start()
    try:
        while time.time() - t_start < a.duration:
            time.sleep(min(30, max(1, a.duration - (time.time() - t_start))))
    finally:
        t_end = time.time()
        S.stop.set(); S.stop_deadline = time.time() + 120
        for t in ths:
            t.join(timeout=1500 if t is not ths[0] else 10)
        coll.join(timeout=200)
        live = requests.get(GWR + "/api/config", headers=H("admin"), timeout=5).json()["scheduler"]
        restore = {}
        if a.grace is not None:
            restore["interactive_grace_s"] = cfg0["interactive_grace_s"]
        if a.mode:
            restore["mode"] = cfg0.get("mode", "agent")
        if restore:
            set_params(**restore)
    wall = time.time() - t_start
    m1 = requests.get(GWR + f"/api/metrics?window_s={int(wall) + 120}", headers=H("admin"), timeout=5).json()
    res = dict(label=tag, args=vars(a), scheduler_live=live, wall_s=round(wall, 1), window_s=round(t_end - t_start, 1))
    res["coding"] = {n: coding_summary([r for r in S.coding if r["name"] == n]) for n in sorted({r["name"] for r in S.coding})}
    res["coding_all"] = coding_summary(S.coding)
    res["coding_failures"] = [dict(name=r["name"], turn=r["turn"], status=r["status"], error=r["error"], ok_status=r["status"] == 200, answer_head=r.get("answer_head"), expected=r.get("expected"), digits_match=r.get("digits_match")) for r in S.coding if not r["ok"]][:20]
    res["frames"] = frame_stats(S.frames, t_start, t_end)
    ok_i = [r for r in S.inter if r["ok"]]
    res["interactive_vision"] = dict(n=len(S.inter), ok=len(ok_i), ttft_mean=mean([r["ttft"] for r in ok_i]), e2e_mean=mean([r["e2e"] for r in ok_i]), e2e_p95=pct([r["e2e"] for r in ok_i], 95),
                                     queue_mean=mean([r["queue"] for r in ok_i]), errors=[r["error"] for r in S.inter if not r["ok"]][:10])
    res["video"] = dict(n=len(S.video), ok=sum(r["ok"] for r in S.video), e2e_mean=mean([r["e2e"] for r in S.video if r["ok"]]), queue_mean=mean([r["queue"] for r in S.video if r["ok"]]), errors=[r["error"] for r in S.video if not r["ok"]][:10])
    res["resources"] = {**resource_summary(S), **res_extra(S)}
    res["leaks"] = leak_scan(S)
    try:
        st1 = requests.get(GWR + "/api/status", headers=H("admin"), timeout=5).json()
        res["status_end"] = {"preproc": st1.get("preproc"), "sources": st1["scheduler"].get("sources"), "counters": st1["scheduler"].get("counters"), "mode": st1["scheduler"].get("mode")}
    except Exception as e:
        res["status_end"] = {"error": str(e)[:100]}
    res["vram_before_mib"], res["vram_after_mib"] = vram0, vram_mib()
    res["gateway_metrics"] = dict(summary=m1["summary"], overhead_ms=m1["gateway_overhead_ms"], counters_delta={k: m1["counters"].get(k, 0) - m0["counters"].get(k, 0) for k in m1["counters"]})
    json.dump(res, open(f"{a.outdir}/o_{tag}.json", "w"), indent=1, default=str)
    json.dump(S.samples, open(f"{a.outdir}/o_{tag}_samples.json", "w"))
    ca, fr, rs = res["coding_all"], res["frames"], res["resources"]
    cam = [v for k, v in fr.items() if k.startswith("camera")]
    sub = sum(v["submitted"] for v in cam); ana = sum(v["analysed"] for v in cam)
    row = dict(timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"), label=tag, mode=a.mode or cfg0.get("mode", "agent"), grace_s=a.grace if a.grace is not None else cfg0["interactive_grace_s"],
               duration_s=round(t_end - t_start), coding_clients=a.coding, coding_n=ca["n"], coding_ok=ca["ok"], pp_tps=ca["pp_mean"], tg_tps=ca["tg_mean"], ttft_mean_s=ca["ttft_mean"],
               e2e_mean_s=ca["e2e_mean"], e2e_p50_s=ca["e2e_p50"], e2e_p95_s=ca["e2e_p95"], e2e_p99_s=ca["e2e_p99"], queue_mean_s=ca["queue_mean"], queue_p95_s=ca["queue_p95"],
               cam_submitted=sub, cam_analysed=ana, cam_dropped=sum(v["dropped"] for v in cam), cam_skipped_cpu=sum(v["skipped_cpu"] for v in cam),
               cam_analysis_rate=round(ana / sub, 3) if sub else "", cam_max_gap_s=max([v["max_gap_s"] for v in cam], default=""),
               interactive_n=res["interactive_vision"]["n"], interactive_ok=res["interactive_vision"]["ok"], video_n=res["video"]["n"], video_ok=res["video"]["ok"],
               gpu_util_avg="/".join(str(x) for x in rs.get("util_avg", [])), vram_peak_mib="/".join(str(x) for x in rs.get("vram_peak_mib", [])),
               temp_max_c="/".join(str(x) for x in rs.get("temp_max_c", [])), power_avg_total_w=rs.get("power_avg_total_w"), cpu_pct_avg=rs.get("cpu_pct_avg"),
               mem_avail_min_mib=rs.get("mem_avail_min_mib"), leaks=len(res["leaks"]), notes=a.notes)
    csvp = f"{a.outdir}/benchmark_results.csv"; new = not os.path.exists(csvp)
    with open(csvp, "a", newline="") as f:
        w = csv.DictWriter(f, CSV_COLS); new and w.writeheader(); w.writerow(row)
    print(json.dumps({k: res[k] for k in ("coding_all", "frames", "interactive_vision", "video", "leaks")}, indent=1, default=str))
    print(json.dumps({k: rs.get(k) for k in ("util_avg", "vram_peak_mib", "temp_max_c", "power_avg_total_w", "cpu_pct_avg", "mem_avail_min_mib", "queue_len_max")}))


if __name__ == "__main__":
    main()
