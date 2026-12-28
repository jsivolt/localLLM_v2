#!/usr/bin/env python3
"""N3 live scheduler tests against the REAL unified llama-server through the gateway (loopback).
Key question: when a client disconnects / cancels, does llama-server really stop computing, and how fast?"""
import json, sys, threading, time
import requests
from n_common import *

GW, BE = "http://127.0.0.1:8088", "http://127.0.0.1:8091"
KB = read_key()
HB = {"Authorization": f"Bearer {KB}"}
def hg(c, **x): return {"Authorization": f"Bearer {gw_key(c)}", "Content-Type": "application/json", **x}
RES = {}


def backend_busy():
    s = requests.get(BE + "/slots", headers=HB, timeout=3).json()
    return sum(1 for x in s if x.get("is_processing"))


def metrics_processing():
    for l in requests.get(BE + "/metrics", headers=HB, timeout=3).text.splitlines():
        if l.startswith("llamacpp:requests_processing"):
            return float(l.split()[-1])
    return None


def wait_backend_idle(t0, limit=30):
    while time.perf_counter() - t0 < limit:
        if backend_busy() == 0:
            return time.perf_counter() - t0
        time.sleep(0.02)
    return None


def wait_gw_idle(limit=60):
    end = time.time() + limit
    while time.time() < end:
        q = requests.get(GW + "/api/queue", headers=hg("admin")).json()
        if q["queue_length"] == 0 and q["running_count"] == 0 and backend_busy() == 0:
            return True
        time.sleep(0.2)
    return False


LONG = {"messages": [{"role": "user", "content": "Write a very long, detailed story about a lighthouse keeper. Do not stop."}], "max_tokens": 3000, "temperature": 0.7,
        "chat_template_kwargs": {"enable_thinking": False}}


def test_disconnect_stream(reps=3):
    out = []
    for i in range(reps):
        assert wait_gw_idle()
        r = requests.post(GW + "/v1/chat/completions", headers=hg("opencode"), data=json.dumps({**LONG, "stream": True}), stream=True, timeout=60)
        tid = r.headers["X-Task-Id"]; n = 0
        t_first = None
        for line in r.iter_lines():
            if line.startswith(b"data:") and b'"content":"' in line:
                n += 1
                if n == 1: t_first = time.perf_counter()
                if time.perf_counter() - t_first > 2.0 and n > 20: break
        busy_before = backend_busy(); t0 = time.perf_counter(); r.close()
        t_idle = wait_backend_idle(t0)
        gw_idle = wait_gw_idle(); t_gw = time.perf_counter() - t0
        task = requests.get(f"{GW}/api/tasks/{tid}", headers=hg("opencode")).json()
        out.append({"rep": i + 1, "chunks_before_close": n, "backend_busy_at_close": busy_before, "backend_idle_after_s": t_idle, "gateway_idle_after_s": round(t_gw, 3),
                    "task_state": task["state"], "cancel_reason": task["cancel_reason"], "confirmation": task["meta"].get("cancel_confirmation")})
        print("disc_stream", out[-1], flush=True)
    RES["disconnect_stream"] = out


def test_disconnect_nonstream(reps=3):
    out = []
    for i in range(reps):
        assert wait_gw_idle()
        t0 = time.perf_counter()
        try:
            requests.post(GW + "/v1/chat/completions", headers=hg("opencode"), data=json.dumps(LONG), timeout=2.5)
        except requests.exceptions.ReadTimeout:
            pass
        t0 = time.perf_counter()
        busy_at = backend_busy(); t_idle = wait_backend_idle(t0)
        wait_gw_idle()
        cl = requests.get(GW + "/api/metrics", headers=hg("admin")).json()["cancel_confirmations"][-1]
        out.append({"rep": i + 1, "backend_busy_after_client_timeout": busy_at, "backend_idle_after_s": t_idle, "confirmation": cl})
        print("disc_nonstream", out[-1], flush=True)
    RES["disconnect_nonstream"] = out


def test_cancel_api(reps=3):
    out = []
    for i in range(reps):
        assert wait_gw_idle()
        r = requests.post(GW + "/v1/chat/completions", headers=hg("opencode"), data=json.dumps({**LONG, "stream": True}), stream=True, timeout=60)
        tid = r.headers["X-Task-Id"]
        it = r.iter_lines(); n = 0
        for line in it:
            if b'"content":"' in line:
                n += 1
            if n >= 15: break
        t0 = time.perf_counter()
        c = requests.post(f"{GW}/api/tasks/{tid}/cancel", headers=hg("opencode")).json()
        dt = time.perf_counter() - t0
        busy = backend_busy()
        tail = b"".join(l for l in it)       # stream must terminate with an error event
        r.close()
        out.append({"rep": i + 1, "cancel_call_s": round(dt, 3), "state": c["state"], "backend_busy_after_cancel_returned": busy, "confirmation": c["backend_stop"],
                    "stream_ended_with_error_event": b"task_cancelled" in tail or b"cancelled" in tail or b'"error"' in tail})
        print("cancel_api", out[-1], flush=True)
    RES["cancel_api"] = out


def small_img_body(text, name="camera_a", W=640, max_tokens=24):
    return {"messages": [user(img_part(name, W), text)], "max_tokens": max_tokens, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}


def test_priority_live():
    """Real backend, one slot: while a coding request runs, queue patrol(P2), coding2(P0), event(P1) and batch(P3). Expected start order: coding2, event, patrol, batch."""
    assert wait_gw_idle()
    sub, done = {}, {}
    def call(name, client, body, kind=None):
        h = hg(client, **({"X-Task-Kind": kind} if kind else {}))
        sub[name] = time.perf_counter()
        r = requests.post(GW + "/v1/chat/completions", headers=h, data=json.dumps(body), timeout=300)
        done[name] = (r.status_code, r.headers.get("X-Task-Id"), r.headers.get("X-Priority"))
    blocker = {"messages": [{"role": "user", "content": "Count from 1 to 400, one number per line."}], "max_tokens": 700, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    ths = [threading.Thread(target=call, args=("blocker", "opencode", blocker))]
    ths[0].start(); time.sleep(0.8)
    plan = [("patrol", "camera_front", small_img_body("Describe briefly."), "patrol"), ("coding2", "opencode2", {**blocker, "max_tokens": 40}, None),
            ("event", "camera_garage", small_img_body("Describe briefly.", "camera_b"), "event"), ("batch", "batch_video", small_img_body("Describe briefly.", "camera_left"), "batch")]
    for n, c, b, k in plan:
        t = threading.Thread(target=call, args=(n, c, b, k)); t.start(); ths.append(t); time.sleep(0.15)
    for t in ths: t.join()
    rows = []
    for n, (st, tid, pr) in done.items():
        task = requests.get(f"{GW}/api/tasks/{tid}", headers=hg("admin")).json()
        rows.append({"name": n, "http": st, "priority": pr, "start_offset_s": round(sub[n] + task["queue_wait_s"] - sub["blocker"], 2), "queue_wait_s": task["queue_wait_s"], "exec_s": task["exec_s"]})
    rows.sort(key=lambda r: r["start_offset_s"])
    RES["priority_live"] = {"observed_start_order": [r["name"] for r in rows], "rows": rows}
    print("priority_live", RES["priority_live"]["observed_start_order"], flush=True)
    for r in rows:
        log_row("N3", "live-1slot", f"priority_{r['name']}", 1, client=r["name"], priority=r["priority"], ok=r["http"] == 200, queue_wait_s=r["queue_wait_s"], r=dict(e2e_s=r["exec_s"]), notes=f"start_offset={r['start_offset_s']}s")


def test_background_hold_grace():
    """After interactive work ends the gateway holds background for interactive_grace_s (default 20 s). Measure the real hold."""
    assert wait_gw_idle()
    r = requests.post(GW + "/v1/chat/completions", headers=hg("opencode"), data=json.dumps({"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 8, "chat_template_kwargs": {"enable_thinking": False}}), timeout=60)
    t0 = time.perf_counter()
    r = requests.post(GW + "/v1/chat/completions", headers=hg("camera_front", **{"X-Task-Kind": "patrol"}), data=json.dumps(small_img_body("Describe briefly.")), timeout=120)
    dt = time.perf_counter() - t0
    task = requests.get(f"{GW}/api/tasks/{r.headers['X-Task-Id']}", headers=hg("admin")).json()
    RES["background_hold"] = {"http": r.status_code, "patrol_total_s": round(dt, 2), "queue_wait_s": task["queue_wait_s"], "exec_s": task["exec_s"]}
    print("background_hold", RES["background_hold"], flush=True)
    # an event (P1) is never held
    r = requests.post(GW + "/v1/chat/completions", headers=hg("opencode"), data=json.dumps({"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 8, "chat_template_kwargs": {"enable_thinking": False}}), timeout=60)
    t0 = time.perf_counter()
    r = requests.post(GW + "/v1/chat/completions", headers=hg("camera_garage", **{"X-Task-Kind": "event"}), data=json.dumps(small_img_body("Describe briefly.", "camera_b")), timeout=120)
    task = requests.get(f"{GW}/api/tasks/{r.headers['X-Task-Id']}", headers=hg("admin")).json()
    RES["event_not_held"] = {"http": r.status_code, "queue_wait_s": task["queue_wait_s"]}
    print("event_not_held", RES["event_not_held"], flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["disc_stream", "disc_nonstream", "cancel_api", "priority", "hold"]
    for w in which:
        {"disc_stream": test_disconnect_stream, "disc_nonstream": test_disconnect_nonstream, "cancel_api": test_cancel_api, "priority": test_priority_live, "hold": test_background_hold_grace}[w]()
    json.dump(RES, open(f"{ROOT}/results/phase_n/n3_live.json", "w"), indent=1)
    print("saved")
