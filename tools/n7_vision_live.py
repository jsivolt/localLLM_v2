#!/usr/bin/env python3
"""Phase N7 live tests of the smart vision scheduling (camera / Bambu P1S style sources) through the Gateway.
Usage: n7_vision_live.py [A|B|C|D|all]. Results -> results/phase_n/n7_<name>.json and benchmark_results.csv. Advisory only: nothing here controls hardware."""
import base64, json, os, sys, threading, time, uuid, random
import requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from n_common import *
from n6_concurrency import text_prompt, GWR

CFG = os.environ.get("N7_CONFIG", "np1_mtp2")
TERMINAL = ("done", "failed", "cancelled", "expired")


def hdr(client):
    return {"Authorization": "Bearer " + gw_key(client), "Content-Type": "application/json"}


def b64(name, W=1280):
    return base64.b64encode(open(f"{IMG}/{name}_{W}.png", "rb").read()).decode()


def post_frame(client, source, name, W=1280, **kw):
    t0 = time.time()
    r = requests.post(GWR + "/api/vision/frames", headers=hdr(client), json=dict(source_id=source, image="data:image/png;base64," + b64(name, W), **kw), timeout=30)
    j = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    return dict(http=r.status_code, t_submit=t0, name=name, **j)


def get_task(client, tid):
    r = requests.get(f"{GWR}/api/tasks/{tid}", headers=hdr(client), timeout=10)
    return r.json() if r.status_code == 200 else {}


def wait_tasks(client, frames, timeout=180):
    """Fill frame['final'] for every queued frame (poll until terminal)."""
    end = time.time() + timeout
    pend = [f for f in frames if f.get("task_id")]
    while pend and time.time() < end:
        for f in list(pend):
            t = get_task(client, f["task_id"])
            if t.get("state") in TERMINAL:
                f["final"] = t; pend.remove(f)
        time.sleep(0.5)


def summarize(frames):
    out = dict(frames=len(frames), skipped=0, queued=0, done=0, expired=0, cancelled=0, failed=0, http_err=0)
    lat = []
    for f in frames:
        if f["http"] == 409:
            out["duplicate_rejected"] = out.get("duplicate_rejected", 0) + 1; continue
        if f["http"] not in (200, 202):
            out["http_err"] += 1; continue
        if f.get("status") == "skipped":
            out["skipped"] += 1; continue
        out["queued"] += 1
        st = (f.get("final") or {}).get("state")
        if st in out:
            out[st] += 1
        if st == "done":
            lat.append(f["final"]["queue_wait_s"] + f["final"]["exec_s"])
    if lat:
        s = sorted(lat); out["latency_s"] = dict(n=len(s), mean=round(sum(s) / len(s), 2), max=round(s[-1], 2), min=round(s[0], 2))
    return out


def queue_probe(stop, samples):
    """Sample the gateway queue once a second: max queued frames per (client,source) must stay <= 1."""
    h = hdr("admin")
    while not stop.is_set():
        try:
            q = requests.get(GWR + "/api/queue", headers=h, timeout=5).json()
            per = {}
            for t in q["queued"]:
                if t.get("source"):
                    k = f'{t["client"]}/{t["source"]}'; per[k] = per.get(k, 0) + 1
            samples.append(dict(t=time.time(), queued=q["queue_length"], per_source=per, running=[(x["client"], x["priority"]) for x in q["running"]]))
        except Exception:
            pass
        stop.wait(1.0)


def coding_loop(stop, out, max_tokens=300, chars=48000):
    """Continuous Coding Agent load (unique ~12K-token prompts)."""
    while not stop.is_set():
        m, chk = text_prompt(chars)
        r = chat(GWR + "/v1", gw_key("opencode"), m, max_tokens=max_tokens, headers={"X-Session-Id": "n7-" + uuid.uuid4().hex[:6]}, stream=True)
        t = r.get("timings", {})
        out.append(dict(ok=bool(r["ok"] and chk(r)), ttft=r["ttft_s"], e2e=r["e2e_s"], tg=t.get("predicted_per_second"), pp=t.get("prompt_per_second"), pt=r["usage"].get("prompt_tokens"), ct=r["usage"].get("completion_tokens"),
                        q=0.0, ts=time.time()))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 2) if xs else None


def coding_stats(rows):
    ok = [r for r in rows if r["ok"]]
    return dict(n=len(rows), ok=len(ok), ttft_mean=mean([r["ttft"] for r in ok]), e2e_mean=mean([r["e2e"] for r in ok]), tg_mean=mean([r["tg"] for r in ok]), pp_mean=mean([r["pp"] for r in ok]))


def save(name, obj):
    os.makedirs(RES_DIR, exist_ok=True)
    json.dump(obj, open(f"{RES_DIR}/n7_{name}.json", "w"), indent=1, default=str)


# ---------------------------------------------------------------- A: camera patrol, idle backend
def test_A(interval=5.0, rounds=18):
    seq = ["camera_a", "camera_a", "camera_a", "camera_b", "camera_b", "camera_b", "camera_a", "camera_a", "camera_left", "camera_left", "camera_center", "camera_center",
           "camera_right", "camera_right", "camera_a", "camera_a", "camera_b", "camera_b"][:rounds]
    res = {}
    frames = {"camera_front": [], "camera_garage": []}
    stop = threading.Event(); probe = []
    pt = threading.Thread(target=queue_probe, args=(stop, probe)); pt.start()

    def cam(client):
        for i, n in enumerate(seq):
            t0 = time.time()
            frames[client].append(post_frame(client, "cam1", n))
            time.sleep(max(0, interval - (time.time() - t0)))
    th = [threading.Thread(target=cam, args=(c,)) for c in frames]
    [t.start() for t in th]; [t.join() for t in th]
    for c in frames:
        wait_tasks(c, frames[c])
    stop.set(); pt.join()
    for c, fs in frames.items():
        s = summarize(fs); ok_json = 0; person_ok = 0
        for f in fs:
            r = (f.get("final") or {}).get("meta", {}).get("result")
            if isinstance(r, dict) and not r.get("parse_error") and {"scene", "person_present", "objects", "anomaly", "anomaly_reason"} <= set(r):
                ok_json += 1; person_ok += int(r["person_present"] is True)
        s.update(valid_json=ok_json, person_detected=person_ok)
        res[c] = s
        for f in fs:
            fin = f.get("final") or {}
            log_row("N7", CFG, "A_camera_idle", client=c, priority=f.get("priority", ""), ok=(f.get("status") == "skipped") or fin.get("state") == "done",
                    r=dict(status=f["http"], e2e_s=(fin.get("queue_wait_s", 0) + fin.get("exec_s", 0))), queue_wait_s=fin.get("queue_wait_s"), notes=f'{f["name"]} {f.get("status")} score={f.get("motion_score")}')
    res["max_pending_per_source"] = max((max(s["per_source"].values()) if s["per_source"] else 0) for s in probe) if probe else None
    res["frames_detail"] = {c: [dict(name=f["name"], status=f.get("status"), reason=f.get("reason"), score=f.get("motion_score"), state=(f.get("final") or {}).get("state")) for f in fs] for c, fs in frames.items()}
    save("A_camera_idle", res); print(json.dumps({k: v for k, v in res.items() if k != "frames_detail"}, indent=1)); return res


# ---------------------------------------------------------------- B: coding agent busy + cameras
def test_B(duration=90.0, interval=5.0):
    out = {}
    base = []; stop = threading.Event(); th = threading.Thread(target=coding_loop, args=(stop, base)); th.start()
    time.sleep(duration); stop.set(); th.join()
    out["coding_alone"] = coding_stats(base)
    print("coding alone", out["coding_alone"])
    time.sleep(3)
    mix = []; stop = threading.Event(); probe = []; ps = threading.Event()
    ct = threading.Thread(target=coding_loop, args=(stop, mix)); pt = threading.Thread(target=queue_probe, args=(ps, probe)); ct.start(); pt.start()
    frames = {"camera_front": [], "camera_garage": []}
    seq = ["camera_a", "camera_b", "camera_left", "camera_center", "camera_right"]

    def cam(client):
        n = int(duration / interval)
        for i in range(n):
            t0 = time.time()
            frames[client].append(post_frame(client, "cam1", seq[(i + (client == "camera_garage")) % len(seq)]))
            time.sleep(max(0, interval - (time.time() - t0)))
    cts = [threading.Thread(target=cam, args=(c,)) for c in frames]
    [t.start() for t in cts]; [t.join() for t in cts]
    stop.set(); ct.join(); time.sleep(2)
    for c in frames:
        wait_tasks(c, frames[c], timeout=60)
    ps.set(); pt.join()
    out["coding_with_cameras"] = coding_stats(mix)
    out["cameras"] = {c: summarize(fs) for c, fs in frames.items()}
    out["max_pending_per_source"] = max((max(s["per_source"].values()) if s["per_source"] else 0) for s in probe) if probe else None
    out["max_queue_len"] = max((s["queued"] for s in probe), default=None)
    a, b = out["coding_alone"], out["coding_with_cameras"]
    out["coding_delta_pct"] = {k: (round((b[k] - a[k]) / a[k] * 100, 1) if a.get(k) and b.get(k) is not None else None) for k in ("ttft_mean", "e2e_mean", "tg_mean", "pp_mean")}
    log_row("N7", CFG, "B_coding_alone", client="opencode", ok=a["ok"] == a["n"], notes=json.dumps(a))
    log_row("N7", CFG, "B_coding_with_cameras", client="opencode", ok=b["ok"] == b["n"], notes=json.dumps(b))
    save("B_coding_plus_cameras", out); print(json.dumps(out, indent=1)); return out


# ---------------------------------------------------------------- C: anomaly confirmation -> P1 event (camera)
def test_C(interval=5.0):
    prompt = "Camera snapshot. Set anomaly=true if a person is visible in the frame, otherwise false. Answer only with JSON."
    seq = ["camera_a", "camera_b", "camera_left", "camera_right", "camera_center", "camera_a", "camera_b", "camera_left"]
    src = "c" + uuid.uuid4().hex[:5]
    fs = []
    for n in seq:
        t0 = time.time(); f = post_frame("camera_front", src, n, prompt=prompt, force=True, ttl_s=60); fs.append(f)
        wait_tasks("camera_front", [f], 60)
        time.sleep(max(0, interval - (time.time() - t0)))
    time.sleep(6)
    ev = requests.get(GWR + "/api/events", headers=hdr("admin"), timeout=10).json()["events"]
    mine = [e for e in ev if e["source"] == src]
    det = []
    for f in fs:
        r = (f.get("final") or {}).get("meta", {}).get("result") or {}
        det.append(dict(name=f["name"], anomaly=r.get("anomaly"), state=(f.get("final") or {}).get("state"), event_task=(f.get("final") or {}).get("meta", {}).get("event_task_id")))
    ev_tasks = []
    for d in det:
        if d["event_task"]:
            t = get_task("admin", d["event_task"]); ev_tasks.append(dict(priority=t.get("priority"), type=t.get("type"), state=t.get("state"), queue_wait_s=t.get("queue_wait_s")))
    res = dict(source=src, frames=det, events=[dict(type=e["type"], action=e["action"], note=e["note"], has_result=bool(e.get("result"))) for e in mine], event_tasks=ev_tasks,
               expected="2 consecutive anomaly frames -> exactly ONE P1 event within the 60 s cooldown; action must be notify_only")
    save("C_anomaly_event", res); print(json.dumps(res, indent=1))
    log_row("N7", CFG, "C_anomaly_event", client="camera_front", priority="P1", ok=len(mine) == 1 and mine[0]["action"].startswith("notify_only"), notes=f"events={len(mine)}")
    return res


# ---------------------------------------------------------------- D: printer monitoring at 15 s
def test_D(interval=15.0):
    scenarios = {"spaghetti": ("printer_spaghetti", "spaghetti", True), "detached": ("printer_detached", "detached_model", True), "warp": ("printer_warp", "warping", None)}
    res = {}
    for label, (img, atype, expect_anom) in scenarios.items():
        src = f"p{label[:3]}" + uuid.uuid4().hex[:4]; fs = []
        names = ["printer_good"] * 3 + [img] * 4
        for n in names:
            t0 = time.time(); f = post_frame("printer_p1s", src, n); fs.append(f)
            wait_tasks("printer_p1s", [f], 60)
            time.sleep(max(0, interval - (time.time() - t0)))
        time.sleep(5)
        ev = [e for e in requests.get(GWR + "/api/events", headers=hdr("admin"), timeout=10).json()["events"] if e["source"] == src]
        det = []
        for f in fs:
            r = (f.get("final") or {}).get("meta", {}).get("result") or {}
            det.append(dict(img=f["name"], status=f.get("status"), anomaly=r.get("anomaly"), anomaly_type=r.get("anomaly_type"), print_state=r.get("print_state"), state=(f.get("final") or {}).get("state")))
        good_fp = sum(1 for d in det[:3] if d["anomaly"] is True)
        bad_hit = sum(1 for d in det[3:] if d["anomaly"] is True)
        res[label] = dict(frames=det, events=[dict(action=e["action"], type=e["type"], note=e["note"]) for e in ev], good_false_positives=good_fp, failure_frames_flagged=f"{bad_hit}/4")
        log_row("N7", CFG, f"D_printer_{label}", client="printer_p1s", priority="P2", ok=good_fp == 0, notes=f"flagged {bad_hit}/4 events={len(ev)} (warp is advisory/unreliable)")
        print(label, json.dumps(res[label], indent=1)[:1500])
    save("D_printer", res); return res


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for k, fn in (("A", test_A), ("B", test_B), ("C", test_C), ("D", test_D)):
        if which in (k, "all"):
            print("=== test", k, flush=True); fn()
