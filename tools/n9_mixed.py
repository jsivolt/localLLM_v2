#!/usr/bin/env python3
"""Phase N9 mixed-workload / stability driver (through the Gateway on 8088 against the unified llama-server).
usage: n9_mixed.py LABEL [--duration S] [--coding N] [--cameras N] [--camera-interval S] [--printer 0|1] [--printer-interval S]
                         [--video-every S] [--vision-loop 0|1] [--grace S] [--think-gap S]
Presets by label: A coding only, B vision only, C coding+camera, C2 (same, interactive grace lowered), D coding+printer, E mixed traffic.
Every coding / vision request has a correctness check; camera and printer frames are checked against the scene ground truth.
Prompts and model answers are held in memory only (for the cross-session leak scan) and are never written to disk."""
import argparse, base64, io, json, os, random, re, statistics as st, subprocess, sys, threading, time, uuid
import requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from n_common import *
from n6_concurrency import corpus, mk_image, mk_video, _j

GWR = "http://127.0.0.1:8088"
GWV = GWR + "/v1"
TERMINAL = ("done", "failed", "cancelled", "expired")
PRESETS = {
    "A": dict(coding=1, cameras=0, printer=0, video_every=0, vision_loop=0, duration=300),
    "B": dict(coding=0, cameras=0, printer=0, video_every=60, vision_loop=1, duration=300),
    "C": dict(coding=1, cameras=1, printer=0, video_every=0, vision_loop=0, duration=300),
    "C2": dict(coding=1, cameras=1, printer=0, video_every=0, vision_loop=0, duration=300, grace=2.0),
    "D": dict(coding=1, cameras=0, printer=1, video_every=0, vision_loop=0, duration=300),
    "E": dict(coding=2, cameras=2, printer=1, video_every=120, vision_loop=0, duration=3600),
}
CODING_CLIENTS = ["opencode", "opencode2"]
CAMERA_CLIENTS = ["camera_front", "camera_garage"]
PRINTER_SEQ = ["good"] * 6 + ["spaghetti"] * 4
OCR_STRINGS = ["INVOICE #2024-0731", "Northwind Robotics GmbH", "2026-03-14", "2026-04-13", "NEMA17", "$129.90", "$ 285.90", "SN-8F3K-2291"]


def H(client):
    return {"Authorization": "Bearer " + gw_key(client), "Content-Type": "application/json"}


# ------------------------------------------------------------------ unique-bytes frame variants (real cameras never repeat bytes exactly)
_vcache, _vlock = {}, threading.Lock()


def frame_variant(name, i, W=1280):
    k = (name, i % 24)
    with _vlock:
        if k not in _vcache:
            from PIL import Image
            im = Image.open(f"{IMG}/{name}_{W}.png").convert("RGB"); px = im.load(); rnd = random.Random(hash(k) & 0xffffffff)
            for _ in range(60):
                x, y = rnd.randrange(im.width), rnd.randrange(im.height)
                p = px[x, y]; px[x, y] = tuple(max(0, min(255, c + rnd.choice((-2, -1, 1, 2)))) for c in p)
            b = io.BytesIO(); im.save(b, "PNG")
            _vcache[k] = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
        return _vcache[k]


class Shared:
    def __init__(self):
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.coding, self.frames, self.inter, self.video = [], [], [], []
        self.samples = []
        self.texts = {}          # name -> list of (secret, answer head) held in memory for the leak scan only
        self.secrets = {}        # name -> set of secrets


def sleep_or_stop(S, s):
    return S.stop.wait(s)


def queue_wait(headers):
    try:
        tid = {k.lower(): v for k, v in (headers or {}).items()}.get("x-task-id")
        if tid:
            return requests.get(f"{GWR}/api/tasks/{tid}", headers=H("admin"), timeout=5).json().get("queue_wait_s")
    except Exception:
        pass
    return None


# ------------------------------------------------------------------ workload threads
def coding_agent(S, client, name, turns=6, gap=3.0, base_chars=24000, turn_chars=9000, max_tokens=200):
    c = corpus()
    while not S.stop.is_set():
        secret = f"SC-{name}-{random.randrange(100000, 999999)}"
        S.secrets.setdefault(name, set()).add(secret)
        sid = f"n9-{name}-{uuid.uuid4().hex[:8]}"
        off = random.randrange(0, max(1, len(c) - base_chars))
        msgs = [{"role": "system", "content": f"You are a coding agent. Session secret code: {secret}. Project notes:\n{c[off:off + base_chars]}"}]
        for turn in range(turns):
            if S.stop.is_set():
                return
            off = random.randrange(0, max(1, len(c) - turn_chars))
            msgs.append({"role": "user", "content": f"Additional notes (turn {turn + 1}):\n{c[off:off + turn_chars]}\n\nWhich secret code was given in the system message? Begin your reply with exactly 'CODE <code>' and then summarize these notes in two sentences."})
            r = chat(GWV, gw_key(client), msgs, stream=True, max_tokens=max_tokens, headers={"X-Session-Id": sid}, timeout=1800)
            tm = r["timings"] or {}
            ok = bool(r["ok"] and f"CODE {secret}" in (r["text"] or "")[:60])
            row = dict(t=time.time(), client=client, name=name, turn=turn + 1, ok=ok, status=r["status"], error=(r["error"] or "")[:120], ttft=r["ttft_s"], e2e=r["e2e_s"], tg=tm.get("predicted_per_second"),
                       pp=tm.get("prompt_per_second"), prompt_n=tm.get("prompt_n"), cache_n=tm.get("cache_n"), ptok=(r["usage"] or {}).get("prompt_tokens"), ctok=(r["usage"] or {}).get("completion_tokens"),
                       queue=queue_wait(r["headers"]), draft_acc=(round(tm["draft_n_accepted"] / tm["draft_n"], 3) if tm.get("draft_n") else None))
            if not ok:
                row["answer_head"] = (r["text"] or "")[:90]
                row["expected"] = secret                                   # random per-session test string, not a credential
                row["digits_match"] = secret.rsplit("-", 1)[-1] in (r["text"] or "")[:60]   # right digits but wrong format (prefix dropped)
            with S.lock:
                S.coding.append(row); S.texts.setdefault(name, []).append((secret, (r["text"] or "")[:300]))
            if not r["ok"]:
                break
            msgs.append({"role": "assistant", "content": r["text"] or ""})
            if sleep_or_stop(S, gap):
                return


def post_frame(client, source, image, **kw):
    t0 = time.time()
    try:
        r = requests.post(GWR + "/api/vision/frames", headers=H(client), json=dict(source_id=source, image=image, **kw), timeout=30)
        j = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        return dict(http=r.status_code, t=t0, **{k: j.get(k) for k in ("status", "task_id", "reason", "motion_score")}, err=(j.get("error") or {}).get("code"))
    except Exception as e:
        return dict(http=0, t=t0, err=type(e).__name__)


def camera_loop(S, client, interval):
    i = 0
    while not S.stop.is_set():
        t0 = time.time()
        if getattr(S, "scene", "alternate") == "patrol":       # realistic patrol: static scene, a 3-frame person-moves episode every 36 frames (~3 min at 5 s)
            name = "camera_b" if i % 36 < 3 and i >= 8 else "camera_a"
        else:
            name = "camera_a" if i % 2 == 0 else "camera_b"    # worst case: every frame shows motion and passes the gate
        f = post_frame(client, "cam1", frame_variant(name, i)); f.update(client=client, kind="camera", img=name)
        with S.lock:
            S.frames.append(f)
        i += 1
        if sleep_or_stop(S, max(0.0, interval - (time.time() - t0))):
            return


def printer_loop(S, interval):
    i = 0
    while not S.stop.is_set():
        t0 = time.time()
        kind = PRINTER_SEQ[i % len(PRINTER_SEQ)]
        f = post_frame("printer_p1s", "p1s", frame_variant("printer_" + kind, i)); f.update(client="printer_p1s", kind="printer", img="printer_" + kind)
        with S.lock:
            S.frames.append(f)
        i += 1
        if sleep_or_stop(S, max(0.0, interval - (time.time() - t0))):
            return


def multi_image():
    return dict(messages=[user("Two camera snapshots follow.", img_part("camera_a", 1280), img_part("camera_b", 1280), "Where is the person in the first image and in the second image? Reply as JSON.")],
                max_tokens=64, schema={"type": "object", "properties": {"first": {"type": "string", "enum": ["left", "center", "right", "none"]}, "second": {"type": "string", "enum": ["left", "center", "right", "none"]}},
                                       "required": ["first", "second"], "additionalProperties": False}, kind="multi_image", check=lambda r: _j(r["text"]) == {"first": "left", "second": "right"})


def ocr():
    return dict(messages=[user("Transcribe all text in this invoice image.", img_part("ocr_invoice", 1280))], max_tokens=400, kind="ocr",
                check=lambda r: sum(s.replace(" ", "") in (r["text"] or "").replace(" ", "") for s in OCR_STRINGS) >= 6)


def interactive_vision_loop(S):
    builders = [mk_image(), mk_image("count_shapes", 1280), ocr, multi_image]
    i = 0
    while not S.stop.is_set():
        spec = builders[i % len(builders)](); i += 1
        r = chat(GWV, gw_key("webui"), spec["messages"], stream=True, max_tokens=spec["max_tokens"], schema=spec.get("schema"), headers={"X-Session-Id": "n9-ui-" + uuid.uuid4().hex[:6]}, timeout=900)
        try:
            ok = bool(r["ok"] and spec["check"](r))
        except Exception:
            ok = False
        tm = r["timings"] or {}
        with S.lock:
            S.inter.append(dict(t=time.time(), kind=spec["kind"], ok=ok, status=r["status"], error=(r["error"] or "")[:120], ttft=r["ttft_s"], e2e=r["e2e_s"], tg=tm.get("predicted_per_second"), queue=queue_wait(r["headers"])))
        if sleep_or_stop(S, 2.0):
            return


def video_loop(S, every):
    while not S.stop.is_set():
        t0 = time.time()
        spec = mk_video()()
        r = chat(GWV, gw_key("batch_video"), spec["messages"], stream=False, max_tokens=spec["max_tokens"], headers={"X-Task-Kind": "video"}, timeout=1200)
        try:
            ok = bool(r["ok"] and spec["check"](r))
        except Exception:
            ok = False
        with S.lock:
            S.video.append(dict(t=t0, ok=ok, status=r["status"], error=(r["error"] or "")[:160], e2e=r["e2e_s"], queue=queue_wait(r["headers"])))
        if sleep_or_stop(S, max(0.0, every - (time.time() - t0))):
            return


def frame_collector(S):
    """Resolve queued frames to their terminal state (tasks are trimmed from the gateway after ~3000 newer ones)."""
    while True:
        stopping = S.stop.is_set()
        with S.lock:
            pend = [f for f in S.frames if f.get("task_id") and "final" not in f and (stopping or time.time() - f["t"] > 4)]
        for f in pend:
            try:
                r = requests.get(f"{GWR}/api/tasks/{f['task_id']}", headers=H("admin"), timeout=5)
                if r.status_code == 404:
                    f["final"] = dict(state="unknown"); continue
                t = r.json()
                if t.get("state") in TERMINAL:
                    m = t.get("meta") or {}
                    f["final"] = dict(state=t["state"], queue_wait_s=t.get("queue_wait_s"), exec_s=t.get("exec_s"), cancel_reason=t.get("cancel_reason"), result=m.get("result"), error=(t.get("error") or {}).get("code"))
            except Exception:
                pass
        if stopping and not any(f.get("task_id") and "final" not in f for f in S.frames):
            return
        if stopping and time.time() > S.stop_deadline:
            return
        time.sleep(3 if stopping else 8)


# ------------------------------------------------------------------ sampler
def proc_rss_mb(pid):
    try:
        for l in open(f"/proc/{pid}/status"):
            if l.startswith("VmRSS"):
                return int(l.split()[1]) // 1024
    except Exception:
        pass
    return None


def read_pid(f):
    try:
        return int(open(f"{ROOT}/run/{f}").read().strip())
    except Exception:
        return None


def meminfo():
    d = {}
    for l in open("/proc/meminfo"):
        k, v = l.split(":"); d[k] = int(v.split()[0]) // 1024
    return d


def sampler(S, every=5.0):
    gpid, bpid = read_pid("gateway.pid"), read_pid("unified.pid")
    while not S.stop.is_set():
        try:
            o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw,clocks.sm", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=8).stdout.strip().splitlines()
            g = [[float(x) for x in l.split(",")] for l in o]
            stt = requests.get(GWR + "/api/status", headers=H("admin"), timeout=5).json()
            q = requests.get(GWR + "/api/queue", headers=H("admin"), timeout=5).json()
            per = {}
            for t in q["queued"]:
                if t.get("source"):
                    k = f'{t["client"]}/{t["source"]}'; per[k] = per.get(k, 0) + 1
            mi = meminfo()
            conds = [c["condition"] + ":" + c["severity"] for c in stt["resources"]["conditions"]]
            S.samples.append(dict(t=time.time(), gpu=g, qlen=q["queue_length"], running=len(q["running"]), per_source_max=max(per.values()) if per else 0, conds=conds, healthy=stt["backends"][0]["healthy"],
                                  gw_rss=proc_rss_mb(gpid), be_rss=proc_rss_mb(bpid), mem_avail=mi.get("MemAvailable"), cpu_load=os.getloadavg()[0]))
        except Exception:
            pass
        S.stop.wait(every)


# ------------------------------------------------------------------ summaries
def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(st.mean(xs), 3) if xs else None


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    return round(xs[min(len(xs) - 1, int(len(xs) * p / 100))], 3) if xs else None


def coding_summary(rows):
    ok = [r for r in rows if r["ok"]]
    return dict(n=len(rows), ok=len(ok), ttft_mean=mean([r["ttft"] for r in ok]), ttft_p95=pct([r["ttft"] for r in ok], 95), e2e_mean=mean([r["e2e"] for r in ok]), e2e_p95=pct([r["e2e"] for r in ok], 95),
                tg_mean=mean([r["tg"] for r in ok]), pp_mean=mean([r["pp"] for r in ok]), queue_mean=mean([r["queue"] for r in ok]), queue_p95=pct([r["queue"] for r in ok], 95),
                cache_hit_turns=sum(1 for r in ok if (r["cache_n"] or 0) > 1000), turn1_ttft_mean=mean([r["ttft"] for r in ok if r["turn"] == 1]), later_ttft_mean=mean([r["ttft"] for r in ok if r["turn"] > 1]),
                draft_acc=mean([r["draft_acc"] for r in ok]))


def frame_summary(frames):
    out = {}
    for f in frames:
        o = out.setdefault(f["client"], dict(submitted=0, skipped_no_motion=0, http_rejected={}, done=0, correct=0, wrong=0, parse_error=0, superseded=0, expired=0, cancelled_other=0, failed=0, unresolved=0, lat=[], qwait=[]))
        o["submitted"] += 1
        if f["http"] not in (200, 202):
            o["http_rejected"][f.get("err") or str(f["http"])] = o["http_rejected"].get(f.get("err") or str(f["http"]), 0) + 1; continue
        if f.get("status") == "skipped":
            o["skipped_no_motion"] += 1; continue
        fin = f.get("final")
        if not fin:
            o["unresolved"] += 1; continue
        s = fin["state"]
        if s == "done":
            o["done"] += 1; o["lat"].append((fin.get("queue_wait_s") or 0) + (fin.get("exec_s") or 0)); o["qwait"].append(fin.get("queue_wait_s") or 0)
            r = fin.get("result")
            if not isinstance(r, dict) or r.get("parse_error"):
                o["parse_error"] += 1; continue
            if f["kind"] == "camera":
                good = r.get("person_present") is True
            else:
                good = r.get("anomaly") == (f["img"] != "printer_good")
            o["correct" if good else "wrong"] += 1
        elif s == "cancelled" and fin.get("cancel_reason") == "superseded":
            o["superseded"] += 1
        elif s == "expired":
            o["expired"] += 1
        elif s == "failed":
            o["failed"] += 1
        else:
            o["cancelled_other"] += 1
    for o in out.values():
        o["latency_mean_s"] = mean(o.pop("lat")); o["queue_wait_mean_s"] = mean(o.pop("qwait"))
    return out


def resource_summary(S):
    sm = S.samples
    if not sm:
        return {}
    n = len(sm[0]["gpu"]); res = {"samples": len(sm)}
    res["vram_peak_mib"] = [int(max(s["gpu"][i][1] for s in sm)) for i in range(n)]
    res["vram_min_free_note"] = "total 12288 MiB per RTX 3060"
    res["util_avg"] = [round(st.mean(s["gpu"][i][0] for s in sm), 1) for i in range(n)]
    res["temp_max_c"] = [int(max(s["gpu"][i][2] for s in sm)) for i in range(n)]
    res["power_max_w"] = [round(max(s["gpu"][i][3] for s in sm), 1) for i in range(n)]
    res["power_avg_total_w"] = round(st.mean(sum(x[3] for x in s["gpu"]) for s in sm), 1)
    res["queue_len_max"] = max(s["qlen"] for s in sm); res["running_max"] = max(s["running"] for s in sm)
    res["pending_per_source_max"] = max(s["per_source_max"] for s in sm)
    res["backend_unhealthy_samples"] = sum(1 for s in sm if not s["healthy"])
    c = {}
    for s in sm:
        for x in s["conds"]:
            c[x] = c.get(x, 0) + 1
    res["resource_conditions_seen"] = c
    k = max(1, min(len(sm) // 6, 60))     # first / last ~5 min (or 1/6 of the run) for drift
    for key in ("gw_rss", "be_rss", "mem_avail"):
        a, b = [s[key] for s in sm[:k] if s[key] is not None], [s[key] for s in sm[-k:] if s[key] is not None]
        if a and b:
            res[key + "_first_mean"], res[key + "_last_mean"] = round(st.mean(a)), round(st.mean(b))
    res["vram_first_mean_mib"] = [round(st.mean(s["gpu"][i][1] for s in sm[:k])) for i in range(n)]
    res["vram_last_mean_mib"] = [round(st.mean(s["gpu"][i][1] for s in sm[-k:])) for i in range(n)]
    res["cpu_load1_avg"] = round(st.mean(s["cpu_load"] for s in sm), 2)
    return res


def leak_scan(S):
    leaks = []
    allsecrets = {s: n for n, ss in S.secrets.items() for s in ss}
    for name, items in S.texts.items():
        for secret, head in items:
            for other, other_name in allsecrets.items():
                if other_name != name and other in head:
                    leaks.append((name, other_name))
    return leaks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--duration", type=float); ap.add_argument("--coding", type=int); ap.add_argument("--cameras", type=int); ap.add_argument("--camera-interval", type=float, default=5.0)
    ap.add_argument("--printer", type=int); ap.add_argument("--printer-interval", type=float, default=15.0); ap.add_argument("--video-every", type=float); ap.add_argument("--vision-loop", type=int)
    ap.add_argument("--grace", type=float); ap.add_argument("--think-gap", type=float, default=3.0); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    p = dict(PRESETS.get(a.label.split("_")[0], PRESETS["A"]))
    for k in ("duration", "coding", "cameras", "printer", "video_every", "vision_loop", "grace"):
        v = getattr(a, k)
        if v is not None:
            p[k] = v
    tag = a.label + (("_" + a.tag) if a.tag else "")
    status0 = requests.get(GWR + "/api/status", headers=H("admin"), timeout=5).json()
    assert status0["backends"][0]["healthy"], "backend not healthy"
    cfg0 = requests.get(GWR + "/api/config", headers=H("admin"), timeout=5).json()["scheduler"]
    grace0 = cfg0["interactive_grace_s"]
    if p.get("grace") is not None:
        requests.patch(GWR + "/api/admin/params", headers=H("admin"), json={"interactive_grace_s": p["grace"]}, timeout=5)
    S = Shared(); S.stop_deadline = 1e18
    vram0 = vram_mib()
    m0 = requests.get(GWR + "/api/metrics?window_s=86400", headers=H("admin"), timeout=5).json()
    ths = [threading.Thread(target=sampler, args=(S,), daemon=True)]
    for i in range(p["coding"]):
        ths.append(threading.Thread(target=coding_agent, args=(S, CODING_CLIENTS[i], f"agent{i + 1}", 6, a.think_gap), daemon=True))
    for i in range(p["cameras"]):
        ths.append(threading.Thread(target=camera_loop, args=(S, CAMERA_CLIENTS[i], a.camera_interval), daemon=True))
    if p["printer"]:
        ths.append(threading.Thread(target=printer_loop, args=(S, a.printer_interval), daemon=True))
    if p["vision_loop"]:
        ths.append(threading.Thread(target=interactive_vision_loop, args=(S,), daemon=True))
    if p["video_every"]:
        ths.append(threading.Thread(target=video_loop, args=(S, p["video_every"]), daemon=True))
    coll = threading.Thread(target=frame_collector, args=(S,), daemon=True)
    t_start = time.time(); print(f"[N9 {tag}] start {time.strftime('%H:%M:%S')} duration={p['duration']}s workload={ {k: v for k, v in p.items() if k != 'duration'} }", flush=True)
    for t in ths:
        t.start()
    coll.start()
    try:
        while time.time() - t_start < p["duration"]:
            time.sleep(min(30, max(1, p["duration"] - (time.time() - t_start))))
            with S.lock:
                nc, nf = len(S.coding), len(S.frames)
            if int(time.time() - t_start) % 300 < 31:
                print(f"[N9 {tag}] t={int(time.time() - t_start)}s coding_reqs={nc} frames={nf} qlen={S.samples[-1]['qlen'] if S.samples else '?'}", flush=True)
    finally:
        S.stop.set()
        S.stop_deadline = time.time() + 120           # let in-flight requests finish
        for t in ths:
            t.join(timeout=1500 if t is not ths[0] else 10)
        coll.join(timeout=200)
        if p.get("grace") is not None:
            requests.patch(GWR + "/api/admin/params", headers=H("admin"), json={"interactive_grace_s": grace0}, timeout=5)
    wall = time.time() - t_start
    m1 = requests.get(GWR + f"/api/metrics?window_s={int(wall) + 120}", headers=H("admin"), timeout=5).json()
    res = dict(label=tag, workload=p, wall_s=round(wall, 1), config_note="np=1 MTP-2 ctx131072" if not os.environ.get("N9_CONFIG") else os.environ["N9_CONFIG"])
    res["coding"] = {n: coding_summary([r for r in S.coding if r["name"] == n]) for n in sorted({r["name"] for r in S.coding})}
    res["coding_all"] = coding_summary(S.coding)
    res["coding_failures"] = [dict(name=r["name"], turn=r["turn"], status=r["status"], error=r["error"]) for r in S.coding if not r["ok"]][:20]
    res["frames"] = frame_summary(S.frames)
    ok_i = [r for r in S.inter if r["ok"]]
    res["interactive_vision"] = dict(n=len(S.inter), ok=len(ok_i), by_kind={k: [sum(1 for r in S.inter if r["kind"] == k and r["ok"]), sum(1 for r in S.inter if r["kind"] == k)] for k in {r["kind"] for r in S.inter}},
                                     ttft_mean=mean([r["ttft"] for r in ok_i]), e2e_mean=mean([r["e2e"] for r in ok_i]), queue_mean=mean([r["queue"] for r in ok_i]), errors=[r["error"] for r in S.inter if not r["ok"]][:10])
    res["video"] = dict(n=len(S.video), ok=sum(r["ok"] for r in S.video), e2e_mean=mean([r["e2e"] for r in S.video if r["ok"]]), queue_mean=mean([r["queue"] for r in S.video if r["ok"]]), errors=[r["error"] for r in S.video if not r["ok"]][:10])
    res["resources"] = resource_summary(S)
    res["leaks"] = leak_scan(S)
    res["vram_before_mib"], res["vram_after_mib"] = vram0, vram_mib()
    res["gateway_metrics"] = dict(summary=m1["summary"], overhead_ms=m1["gateway_overhead_ms"], counters_delta={k: m1["counters"].get(k, 0) - m0["counters"].get(k, 0) for k in m1["counters"]})
    json.dump(res, open(f"{RES_DIR}/n9_{tag}.json", "w"), indent=1, default=str)
    with open(f"{RES_DIR}/n9_{tag}_samples.json", "w") as f:
        json.dump(S.samples, f)
    ca = res["coding_all"]
    log_row("N9", "np1_mtp2", f"{tag}_coding", client="opencode", ok=(ca["ok"] == ca["n"]) if ca["n"] else None,
            notes=json.dumps({k: ca[k] for k in ("n", "ok", "ttft_mean", "e2e_mean", "tg_mean", "queue_mean")}))
    print(json.dumps({k: res[k] for k in ("coding_all", "frames", "interactive_vision", "video", "resources", "leaks")}, indent=1, default=str))


if __name__ == "__main__":
    main()
