#!/usr/bin/env python3
"""Phase N9 Scenario F — failure recovery. Faults are injected only into TEST services:
  the Gateway test instance, the Phase N unified llama-server on 8091 (not production 8090), or a fake backend (pytest).
usage: n9_failure.py F1 [F2 ...]      (F1 invalid input, F2 queue full, F3 client disconnect, F4 request timeout (test gateway :8089),
                                       F5 gateway restart, F6 llama-server restart, F7 llama-server crash (kill -9), F8 fake-backend OOM / disconnect via pytest)
Results are merged into results/phase_n/n9_F.json. Prompts and model answers are not stored."""
import http.client, json, os, subprocess, sys, threading, time, uuid
import requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from n_common import *
from n6_concurrency import text_prompt, mk_camera, mk_short

GW = "http://127.0.0.1:8088"
TGW = "http://127.0.0.1:8089"
BE = "http://127.0.0.1:8091"
OUT = os.environ.get("N9F_OUT", f"{RES_DIR}/n9_F.json")   # Phase O sets N9F_OUT so the frozen Phase N results are not touched
ENV = dict(os.environ, PYTHONWARNINGS="ignore")


def H(client, base=None):
    return {"Authorization": "Bearer " + gw_key(client), "Content-Type": "application/json"}


def be_slots():
    try:
        return requests.get(BE + "/slots", headers={"Authorization": "Bearer " + read_key()}, timeout=3).json()
    except Exception:
        return None


def wait_idle(timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = be_slots()
        if s is not None and not any(x.get("is_processing") for x in s):
            return round(time.time() - t0, 2)
        time.sleep(0.25)
    return None


def gw_state():
    q = requests.get(GW + "/api/queue", headers=H("admin"), timeout=5).json()
    return dict(queued=q["queue_length"], running=len(q["running"]))


def wait_gw_clear(timeout=40):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = gw_state()
        if s["queued"] == 0 and s["running"] == 0:
            return round(time.time() - t0, 2)
        time.sleep(0.5)
    return None


def canary(base=GW, client="opencode"):
    spec = mk_short()()
    r = chat(base + "/v1", gw_key(client), spec["messages"], stream=False, max_tokens=spec["max_tokens"], timeout=120)
    return bool(r["ok"] and spec["check"](r)), r


def save(name, ok, evidence):
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[name] = dict(passed=ok, evidence=evidence, ts=time.strftime("%Y-%m-%dT%H:%M:%S"))
    json.dump(d, open(OUT, "w"), indent=1, default=str)
    print(f"=== {name}: {'PASS' if ok else 'FAIL'}\n{json.dumps(evidence, indent=1, default=str)}", flush=True)
    if "N9F_OUT" not in os.environ:
        log_row("N9", "np1_mtp2", name, ok=ok, notes=json.dumps(evidence, default=str)[:400])


def long_body(chars=48000, max_tokens=600, stream=True):
    m, _ = text_prompt(chars)
    b = {"model": "qwen4-35b-a3b", "messages": m, "max_tokens": max_tokens, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    if stream:
        b["stream"] = True
    return b


# ------------------------------------------------------------------------------------------ F1
def F1():
    ev, ok = {}, True
    key = gw_key("opencode")
    h = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    def post(path, data, hh=h, raw=False):
        r = requests.post(GW + path, headers=hh, data=data if raw else json.dumps(data), timeout=60)
        try:
            j = r.json()
        except Exception:
            j = {}
        return r.status_code, (j.get("error") or {}).get("code") if isinstance(j, dict) else None, ((j.get("error") or {}).get("message") or "")[:100] if isinstance(j, dict) else ""
    big_ctx = [{"role": "user", "content": "x" * 700000}]
    cases = {
        "malformed_json": post("/v1/chat/completions", "{not json", raw=True),
        "missing_messages": post("/v1/chat/completions", {"model": "m"}),
        "empty_messages": post("/v1/chat/completions", {"messages": []}),
        "bad_role": post("/v1/chat/completions", {"messages": [{"role": "banana", "content": "hi"}], "max_tokens": 8}),
        "bad_base64_image": post("/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "text", "text": "what"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,@@@@"}}]}], "max_tokens": 8}),
        "context_overflow": post("/v1/chat/completions", {"messages": big_ctx, "max_tokens": 64}),
        "no_key": post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}, hh={"Content-Type": "application/json"}),
        "wrong_key": post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}, hh={"Authorization": "Bearer wrong", "Content-Type": "application/json"}),
        "frame_bad_base64": post("/api/vision/frames", {"source_id": "x", "image": "%%%%"}, hh=H("camera_front")),
        "frame_from_coding_client": post("/api/vision/frames", {"source_id": "x", "image": "data:image/png;base64,AAAA"}),
        "admin_endpoint_as_coding": (requests.get(GW + "/api/config", headers=h, timeout=10).status_code, None, ""),
        "unknown_task": (requests.get(GW + "/api/tasks/t-nope", headers=H("admin"), timeout=10).status_code, None, ""),
    }
    expect = {"malformed_json": (400, 422), "missing_messages": (400, 422), "empty_messages": (400, 422), "bad_role": (400, 422, 500, 502), "bad_base64_image": (400, 422, 500, 502), "context_overflow": (400, 413),
              "no_key": (401,), "wrong_key": (401,), "frame_bad_base64": (400, 422), "frame_from_coding_client": (403,), "admin_endpoint_as_coding": (403,), "unknown_task": (404,)}
    for k, v in cases.items():
        good = v[0] in expect[k]
        ok &= good
        ev[k] = dict(status=v[0], code=v[1], message=v[2], expected=list(expect[k]), ok=good)
    ev["backend_idle_after_s"] = wait_idle(20); ok &= ev["backend_idle_after_s"] is not None
    c, _ = canary(); ev["canary_after_invalid_input"] = c; ok &= c
    ev["health"] = requests.get(GW + "/health", timeout=5).status_code; ok &= ev["health"] == 200
    save("F1_invalid_input", ok, ev)


# ------------------------------------------------------------------------------------------ F2
def F2():
    """Back-pressure: (a) default rate limit, (b) per-client queue limit, (c) global queue full — all while a long coding request holds the backend."""
    from n9_mixed import frame_variant
    ev, ok = {}, True
    cfg0 = requests.get(GW + "/api/config", headers=H("admin"), timeout=5).json()
    rpm0 = {c: cfg0["classes"]["camera"]["rpm"] for c in ("camera_front", "camera_garage")}      # restore the class default
    mq0 = cfg0["scheduler"]["max_queue"]
    def patch(d):
        return requests.patch(GW + "/api/admin/params", headers=H("admin"), json=d, timeout=5).status_code
    def send(client, i, src):
        r = requests.post(GW + "/api/vision/frames", headers=H(client), json=dict(source_id=src, image=frame_variant("camera_a" if i % 2 else "camera_b", i + 100), force=True, ttl_s=60), timeout=30)
        code = r.json().get("status") if r.status_code < 300 else (r.json().get("error") or {}).get("code")
        return [r.status_code, code, r.headers.get("Retry-After")]
    holder = {}
    def hold():
        r = requests.post(GW + "/v1/chat/completions", headers=H("opencode"), json=long_body(48000, 300, stream=False), timeout=300); holder["status"] = r.status_code
    t = threading.Thread(target=hold); t.start(); time.sleep(1.5)
    try:
        ra = [send("camera_front", i, f"ra{i}") for i in range(8)]
        ev["a_default_rate_limit"] = dict(responses=ra, accepted=sum(1 for x in ra if x[0] == 202), limited=sum(1 for x in ra if x[0] == 429 and x[1] == "rate_limit_exceeded"), retry_after_on_all_429=all(x[2] for x in ra if x[0] == 429))
        ok &= ev["a_default_rate_limit"]["limited"] >= 1 and ev["a_default_rate_limit"]["retry_after_on_all_429"]
        wait_gw_clear(120)
        t.join(); t = threading.Thread(target=hold); t.start(); time.sleep(1.5)     # hold the backend again
        patch({"client_rpm": {"camera_front": 600, "camera_garage": 600}})
        rb = [send("camera_front", i, f"rb{i}") for i in range(8)]
        ev["b_per_client_queue_limit"] = dict(responses=rb, accepted=sum(1 for x in rb if x[0] == 202), rejected=[x[1] for x in rb if x[0] == 429], retry_after_on_all_429=all(x[2] for x in rb if x[0] == 429))
        ok &= ev["b_per_client_queue_limit"]["accepted"] == 4 and set(ev["b_per_client_queue_limit"]["rejected"]) == {"client_queue_limit"}
        patch({"max_queue": 4})
        rc = [send("camera_garage", i, f"rc{i}") for i in range(2)]
        ev["c_global_queue_full"] = dict(max_queue_set_to=4, responses=rc, retry_after_on_all_429=all(x[2] for x in rc if x[0] == 429))
        ok &= all(x[0] == 429 and x[1] == "queue_full" for x in rc)
        p0 = requests.post(GW + "/v1/chat/completions", headers=H("opencode2"), json={"messages": [{"role": "user", "content": "Reply with the single word OK."}], "max_tokens": 8, "chat_template_kwargs": {"enable_thinking": False}}, timeout=300)
        ev["c_p0_still_admitted_when_queue_full"] = dict(status=p0.status_code); ok &= p0.status_code == 200
    finally:
        patch({"max_queue": mq0, "client_rpm": rpm0})
    t.join(); ev["coding_request_status"] = holder.get("status"); ok &= holder.get("status") == 200
    ev["gateway_clear_after_s"] = wait_gw_clear(120); ok &= ev["gateway_clear_after_s"] is not None
    ev["queue_after"] = gw_state(); ev["params_restored"] = dict(max_queue=mq0, client_rpm=rpm0)
    save("F2_queue_full", ok, ev)


# ------------------------------------------------------------------------------------------ F3
def _raw_post(host, port, path, headers, body):
    c = http.client.HTTPConnection(host, port, timeout=30)
    c.request("POST", path, body=json.dumps(body), headers=headers)
    return c


def F3():
    ev, ok = {}, True
    cases = [("nonstream_during_prefill", False, 2.5, False), ("stream_during_prefill", True, 2.5, False), ("stream_during_decode", True, 0, True)]
    for name, stream, delay, read_first in cases:
        res = []
        for rep in range(3):
            body = long_body(48000 if not read_first else 12000, 800, stream=stream)
            c = _raw_post("127.0.0.1", 8088, "/v1/chat/completions", {**H("opencode"), "X-Session-Id": "n9-disc-" + uuid.uuid4().hex[:6]}, body)
            if read_first:
                r = c.getresponse(); r.fp.readline(); t_first = time.time()
                for _ in range(40):           # read some decoded tokens, then vanish
                    r.fp.readline()
            else:
                time.sleep(delay)
            t0 = time.time(); c.close()
            idle = wait_idle(40)
            clear = wait_gw_clear(40)
            res.append(dict(backend_idle_after_s=round(idle + 0.0, 2) if idle is not None else None, gateway_clear_after_s=clear))
            ok &= idle is not None and clear is not None
            time.sleep(1)
        ev[name] = res
    log = requests.get(GW + "/api/metrics", headers=H("admin"), timeout=5).json()["cancel_confirmations"][-9:]
    ev["gateway_cancel_log_last9"] = log
    ev["all_confirmed_idle"] = all(x.get("backend_confirmed_idle") for x in log) if log else None
    c, _ = canary(); ev["canary_after"] = c; ok &= c
    save("F3_client_disconnect", ok, ev)


# ------------------------------------------------------------------------------------------ F4
def F4():
    ev, ok = {}, True
    for _ in range(40):
        try:
            if requests.get(TGW + "/health", timeout=2).status_code == 200:
                break
        except Exception:
            time.sleep(1)
    msgs = [{"role": "user", "content": "Write a very long, detailed essay (about 1500 words) about the history of computing."}]
    body = {"model": "qwen4-35b-a3b", "messages": msgs, "max_tokens": 1500, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time(); r = requests.post(TGW + "/v1/chat/completions", headers=H("opencode"), json=body, timeout=120)
    ev["nonstream"] = dict(status=r.status_code, after_s=round(time.time() - t0, 2), error=(r.json().get("error") or {}).get("code") if r.headers.get("content-type", "").startswith("application/json") else None)
    ev["nonstream"]["backend_idle_after_s"] = wait_idle(30)
    ok &= r.status_code == 504 and ev["nonstream"]["error"] == "max_exec_exceeded" and ev["nonstream"]["backend_idle_after_s"] is not None
    body["stream"] = True
    t0 = time.time(); tokens, tail = 0, ""
    try:
        with requests.post(TGW + "/v1/chat/completions", headers=H("opencode"), json=body, timeout=120, stream=True) as rs:
            ev["stream_http_status"] = rs.status_code
            for line in rs.iter_lines():
                if line.startswith(b"data:"):
                    tokens += 1; tail = line[:200].decode("utf8", "ignore")
    except Exception as e:
        tail = "client exception " + type(e).__name__
    ev["stream"] = dict(after_s=round(time.time() - t0, 2), sse_events=tokens, last_event=tail, backend_idle_after_s=wait_idle(30))
    ok &= ev["stream"]["backend_idle_after_s"] is not None and ev["stream"]["after_s"] < 20
    c, rr = canary(TGW); ev["canary_after_on_test_gateway"] = c; ok &= c
    save("F4_request_timeout", ok, ev)


# ------------------------------------------------------------------------------------------ F5
def F5():
    ev, ok = {}, True
    body = long_body(24000, 600, stream=True)
    state = {}
    def reader():
        t0 = time.time(); n = 0
        try:
            with requests.post(GW + "/v1/chat/completions", headers=H("opencode"), json=body, timeout=120, stream=True) as r:
                state["status"] = r.status_code
                for line in r.iter_lines():
                    if line.startswith(b"data:"):
                        n += 1
            state["end"] = "stream ended normally"
        except Exception as e:
            state["end"] = "client error: " + type(e).__name__
        state["events"] = n; state["after_s"] = round(time.time() - t0, 2)
    th = threading.Thread(target=reader); th.start(); time.sleep(5)
    t_stop = time.time()
    subprocess.run([f"{ROOT}/scripts/stop_gateway.sh"], capture_output=True, env=ENV)
    th.join(30)
    ev["client_view"] = state
    ev["gateway_down_after_s"] = round(time.time() - t_stop, 2)
    ev["backend_idle_after_gateway_stop_s"] = wait_idle(60); ok &= ev["backend_idle_after_gateway_stop_s"] is not None
    ev["backend_health_while_gateway_down"] = requests.get(BE + "/health", timeout=5).status_code
    t_start = time.time()
    p = subprocess.run([f"{ROOT}/scripts/start_gateway.sh"], capture_output=True, text=True, env=ENV)
    ev["gateway_restart_s"] = round(time.time() - t_start, 2); ev["start_output"] = p.stdout.strip()[-120:]
    ok &= p.returncode == 0
    time.sleep(2)
    st = requests.get(GW + "/api/status", headers=H("admin"), timeout=5).json()
    ev["status_after"] = dict(backend_healthy=st["backends"][0]["healthy"], slots=st["backends"][0]["slots"], queue=st["scheduler"]["queue_length"], running=st["scheduler"]["running_count"])
    ok &= ev["status_after"]["backend_healthy"] and ev["status_after"]["running"] == 0
    c, _ = canary(); ev["canary_after"] = c; ok &= c
    save("F5_gateway_restart", ok, ev)


# ------------------------------------------------------------------------------------------ F6 / F7
def _server_cycle(name, how, cam="camera_front"):
    ev, ok = {}, True
    body = long_body(24000, 600, stream=True)
    state = {}
    def reader():
        t0 = time.time(); n = 0
        try:
            with requests.post(GW + "/v1/chat/completions", headers=H("opencode"), json=body, timeout=180, stream=True) as r:
                state["status"] = r.status_code
                for line in r.iter_lines():
                    if line.startswith(b"data:"):
                        n += 1; last = line[:200].decode("utf8", "ignore")
                        state["last_event"] = last
                        if '"error"' in last:
                            state["error_event"] = last
            state["end"] = "stream closed"
        except Exception as e:
            state["end"] = "client error: " + type(e).__name__
        state["events"] = n; state["after_s"] = round(time.time() - t0, 2)
    th = threading.Thread(target=reader); th.start(); time.sleep(4)
    from n9_mixed import frame_variant
    queued_frame = requests.post(GW + "/api/vision/frames", headers=H(cam), json=dict(source_id="f-held", image=frame_variant("camera_a", 3), force=True, ttl_s=120), timeout=10).json()
    ev["held_frame_before_fault"] = queued_frame.get("status")
    pid = int(open(f"{ROOT}/run/unified.pid").read())
    t_fault = time.time()
    if how == "crash":
        os.kill(pid, 9)
    else:
        subprocess.run([f"{ROOT}/scripts/stop_unified_server.sh"], capture_output=True, env=ENV)
    th.join(60)
    ev["in_flight_client_view"] = state; ev["fault_to_client_error_s"] = round(time.time() - t_fault, 2)
    time.sleep(3)
    t1 = time.time()
    r = requests.post(GW + "/v1/chat/completions", headers=H("opencode"), json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}, timeout=60)
    ev["new_request_while_down"] = dict(status=r.status_code, after_s=round(time.time() - t1, 2), code=(r.json().get("error") or {}).get("code"))
    ok &= r.status_code in (502, 503, 504) and (time.time() - t1) < 20
    t_h = time.time(); hs = None
    while time.time() - t_h < 25:         # health uses hysteresis: 3 consecutive failed 3 s probes
        hs = requests.get(GW + "/health", timeout=5).status_code
        if hs == 503:
            break
        time.sleep(0.5)
    ev["gateway_health_503_detected_after_s"] = round(time.time() - t_fault, 1) if hs == 503 else None; ok &= hs == 503
    fr = requests.post(GW + "/api/vision/frames", headers=H(cam), json=dict(source_id="f-down", image=frame_variant("camera_b", 4), force=True), timeout=10)
    ev["new_frame_while_down"] = fr.status_code
    qs = []
    for _ in range(10):
        qs.append(gw_state()); time.sleep(1)
    ev["queue_state_while_down_10s"] = qs[-1]; ok &= qs[-1]["running"] == 0
    ev["held_frame_final_state"] = requests.get(f"{GW}/api/tasks/{queued_frame.get('task_id')}", headers=H("admin"), timeout=5).json().get("state") if queued_frame.get("task_id") else None
    if how == "crash":
        subprocess.run([f"{ROOT}/scripts/stop_unified_server.sh"], capture_output=True, env=ENV)    # clears the stale pid file
    t_s = time.time()
    p = subprocess.run([f"{ROOT}/scripts/start_unified_server.sh"], capture_output=True, text=True, env=dict(ENV, NP="1", MTP_N="2"), timeout=600)
    ev["server_start_s"] = round(time.time() - t_s, 1); ev["server_start_rc"] = p.returncode; ev["server_canary_line"] = [l for l in p.stdout.splitlines() if "canary" in l.lower() or "READY" in l][:3]
    ok &= p.returncode == 0
    t_r = time.time(); healthy = False
    for _ in range(120):
        try:
            if requests.get(GW + "/health", timeout=2).status_code == 200:
                healthy = True; break
        except Exception:
            pass
        time.sleep(1)
    ev["gateway_recovered"] = healthy; ev["gateway_recovery_after_backend_ready_s"] = round(time.time() - t_r, 1); ok &= healthy
    st = requests.get(GW + "/api/status", headers=H("admin"), timeout=5).json()
    ev["slots_after"] = st["backends"][0]["slots"]; ev["queue_after"] = gw_state()
    c, rr = canary(); ev["text_canary_after"] = c; ok &= c
    spec = mk_camera()(); rv = chat(GW + "/v1", gw_key("camera_front"), spec["messages"], stream=False, max_tokens=256, schema=spec["schema"], headers=spec.get("headers"), timeout=120)
    ev["vision_canary_after"] = bool(rv["ok"] and spec["check"](rv)); ok &= ev["vision_canary_after"]
    ev["vision_canary_detail"] = dict(ok=rv["ok"], status=rv.get("status"), text=(rv.get("text") or "")[:120], error=str(rv.get("error"))[:120])
    ev["unique_server_processes"] = len(subprocess.run("ps aux | grep '[l]lama-server.*Qwen4' | grep -v grep", shell=True, capture_output=True, text=True).stdout.strip().splitlines())
    ok &= ev["unique_server_processes"] == 1
    save(name, ok, ev)


def F6():
    _server_cycle("F6_llama_server_restart", "graceful")


def F7():
    _server_cycle("F7_llama_server_crash_kill9", "crash", cam="camera_garage")


# ------------------------------------------------------------------------------------------ F8
def F8():
    p = subprocess.run(["python3", "-m", "pytest", "inference_gateway/tests/test_gateway_e2e.py", "-q", "-k", "oom or backend_down or upstream_error or stale", "-p", "no:cacheprovider"], cwd=ROOT, capture_output=True, text=True, env=ENV, timeout=300)
    tail = p.stdout.strip().splitlines()[-3:]
    save("F8_fake_backend_oom_and_disconnect", p.returncode == 0, dict(pytest_tail=tail, note="OOM text injected by a fake backend; a real GPU OOM was NOT induced (it would risk the shared GPUs)"))


if __name__ == "__main__":
    for n in sys.argv[1:] or ["F1"]:
        globals()[n]()
