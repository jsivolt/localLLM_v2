"""End-to-end gateway tests against a fake llama-server (real sockets, real uvicorn): auth, validation, budgets, priorities, cancel/disconnect
propagation, error normalisation, isolation, resource pause, vision frames."""
import base64, hashlib, io, json, os, socket, tempfile, threading, time
import pytest, requests, uvicorn
from PIL import Image

from inference_gateway.app import create_app
from inference_gateway.config import Config, hash_key
from inference_gateway.tests.fake_backend import FakeBackend

KEYS = {c: f"test-{c}-key-0123456789abcdef" for c in ("opencode", "opencode2", "camera1", "camera2", "printer", "batch", "admin", "webui")}
CLS = {"opencode": "coding_agent", "opencode2": "coding_agent", "camera1": "camera", "camera2": "camera", "printer": "printer", "batch": "batch", "admin": "admin", "webui": "interactive_vision"}


class Env:
    pass


@pytest.fixture(scope="module")
def env():
    fb = FakeBackend(slots=1).start()
    tmp = tempfile.mkdtemp()
    ov = {"backends": [{"id": "fake", "url": fb.url, "capabilities": ["text", "vision", "video"], "model": "fake"}],
          "clients": {c: {"class": CLS[c], "key_sha256": hash_key(k)} for c, k in KEYS.items()},
          "history": {"sqlite_path": os.path.join(tmp, "h.sqlite"), "sample_interval_s": 1.0},
          "resources": {"backend_health_interval_s": 0.3, "backend_unhealthy_after": 2, "pause_background_on": ["oom", "backend_unhealthy"], "min_free_vram_mib_background": 0,
                        "min_free_vram_mib": 0, "temp_warn_c": 200, "temp_pause_c": 201},
          "scheduler": {"cancel_confirm_s": 3.0, "interactive_grace_s": 0.3, "starvation_s": 30, "max_queue": 12},
          "vision": {"motion_threshold": 0.02, "motion_max_skip_s": 600, "event_cooldown_s": 0.0}}
    cfg = Config.load(path="/nonexistent", overrides=ov)
    cfg["clients"]["camera1"].update({"rpm": 600}); cfg["clients"]["camera2"].update({"rpm": 600}); cfg["clients"]["printer"].update({"rpm": 600})
    app = create_app(cfg)
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=server.run, daemon=True); th.start()
    for _ in range(100):
        if server.started: break
        time.sleep(0.05)
    e = Env(); e.fb, e.gw, e.url, e.cfg = fb, app.state.gw, f"http://127.0.0.1:{port}", cfg
    time.sleep(0.5)
    yield e
    server.should_exit = True; th.join(5); fb.stop()


def H(c): return {"Authorization": f"Bearer {KEYS[c]}"}
def msg(text, **kw): return {"messages": [{"role": "user", "content": text}], **kw}


def post(env, client, body, headers=None, **kw):
    return requests.post(env.url + "/v1/chat/completions", json=body, headers={**H(client), **(headers or {})}, timeout=kw.pop("timeout", 30), **kw)


def wait_idle(env, t=8):
    end = time.time() + t
    while time.time() < end:
        s = env.gw.scheduler
        if not s.queue and not s.running and env.fb.active == 0:
            return
        time.sleep(0.05)
    raise AssertionError("not idle")


def png(w=64, h=36, color=(255, 0, 0), noise=False):
    im = Image.new("RGB", (w, h), color)
    if noise:
        for i in range(0, w, 4):
            im.putpixel((i, i % h), (0, 255, 0))
    b = io.BytesIO(); im.save(b, "PNG"); return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def test_health_open_and_auth_required(env):
    assert requests.get(env.url + "/health").status_code == 200
    assert requests.get(env.url + "/v1/models").status_code == 401
    r = requests.post(env.url + "/v1/chat/completions", json=msg("x"), headers={"Authorization": "Bearer wrong"})
    assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key"
    assert requests.get(env.url + "/v1/models", headers=H("opencode")).json()["data"][0]["id"] == "fake"


def test_basic_roundtrip_and_headers(env):
    r = post(env, "opencode", msg("hello NAME:basic"))
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "ok basic"
    assert r.headers["X-Priority"] == "P0" and r.headers["X-Task-Id"] and float(r.headers["X-Gateway-Overhead-Ms"]) < 50


def test_client_cannot_promote_priority(env):
    r = post(env, "camera1", msg("x"), headers={"X-Task-Kind": "interactive"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "kind_not_permitted"
    r = post(env, "camera1", msg("hi NAME:cam"), headers={"X-Task-Kind": "event"}); assert r.headers["X-Priority"] == "P1"
    r = post(env, "camera1", msg("hi NAME:cam"), headers={"X-Task-Kind": "patrol"}); assert r.headers["X-Priority"] == "P2"
    r = post(env, "opencode", msg("x"), headers={"X-Task-Kind": "event"}); assert r.status_code == 403
    r = post(env, "opencode", msg("hi NAME:o"), headers={"X-Priority": "0", "X-Task-Kind": "interactive"}); assert r.status_code == 200


def test_validation_errors(env):
    assert post(env, "opencode", {"messages": []}).status_code == 400
    r = post(env, "opencode", {"messages": [{"role": "banana", "content": "x"}]}); assert r.status_code == 400 and "role" in r.json()["error"]["message"]
    assert post(env, "opencode", msg("x", max_tokens=-5)).status_code == 400
    r = requests.post(env.url + "/v1/chat/completions", data="not json", headers=H("opencode")); assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_json"
    r = post(env, "opencode", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://example.com/a.png"}}]}]})
    assert r.status_code == 400 and r.json()["error"]["code"] == "remote_media_not_allowed"


def test_context_budget_enforced_with_clear_error(env):
    r = post(env, "camera1", msg("word " * 20000), headers={"X-Task-Kind": "patrol"})
    e = r.json()["error"]
    assert r.status_code == 400 and e["code"] == "context_length_exceeded" and e["budget"] == 8192 and e["estimated_input_tokens"] > 8192
    assert post(env, "opencode", msg("word " * 20000 + " NAME:big")).status_code == 200      # coding budget is 128K


def test_request_shaping_strips_slot_fields_and_sets_cache_policy(env):
    env.fb.bodies.clear()
    post(env, "camera1", msg("a NAME:c1", id_slot=0, lora=[{"id": 0}], max_tokens=100000), headers={"X-Task-Kind": "patrol"})
    b = env.fb.bodies[-1]
    assert "id_slot" not in b and "lora" not in b and b["cache_prompt"] is False and b["max_tokens"] == 512     # clamped to camera cap
    r = post(env, "opencode", msg("a NAME:c2", max_tokens=99999))
    assert r.headers["X-Gateway-Max-Tokens-Clamped"] == "16384" and env.fb.bodies[-1]["max_tokens"] == 16384 and "cache_prompt" not in env.fb.bodies[-1]
    post(env, "opencode", msg("a NAME:c3")); assert env.fb.bodies[-1]["max_tokens"] == 4096


def test_upstream_error_is_normalised_and_preserved(env):
    r = post(env, "opencode", msg("CTXERR"))
    e = r.json()["error"]
    assert r.status_code == 400 and e["code"] == "context_length_exceeded" and "exceeds the available context" in json.dumps(e["upstream"])
    wait_idle(env)


def test_streaming_passthrough_and_metrics(env):
    r = post(env, "opencode", msg("s NAME:stream", stream=True), stream=True)
    body = b"".join(r.iter_content(None))
    assert r.status_code == 200 and body.count(b'"content":"tok"') == 3 and body.rstrip().endswith(b"[DONE]")
    wait_idle(env)
    t = env.gw.scheduler.tasks[r.headers["X-Task-Id"]]
    assert t.meta["completion_tokens"] == 3 and t.meta["tg_tps"] == 50.0 and t.meta["ttft_s"] is not None


def test_stream_client_disconnect_cancels_backend_work(env):
    env.fb.cancelled.clear()
    r = post(env, "opencode", msg("long NAME:disc SLEEP:20", stream=True), stream=True)
    it = r.iter_content(None); next(it); next(it)
    tid = r.headers["X-Task-Id"]
    r.close()
    time.sleep(0.2)
    wait_idle(env, 8)
    assert "disc" in env.fb.cancelled and env.fb.active == 0
    t = env.gw.scheduler.tasks[tid]
    assert t.cancel_reason == "client_disconnect" and t.meta["cancel_confirmation"]["backend_confirmed_idle"]


def test_nonstream_client_disconnect_cancels_backend_work(env):
    env.fb.cancelled.clear()
    with pytest.raises(requests.exceptions.ReadTimeout):
        post(env, "opencode", msg("long NAME:disc2 SLEEP:20"), timeout=1.0)
    wait_idle(env, 8)
    assert "disc2" in env.fb.cancelled


def test_cancel_api_running_and_queued_and_ownership(env):
    env.fb.cancelled.clear()
    res = {}
    def long():
        res["r"] = post(env, "opencode", msg("long NAME:run SLEEP:20"))
    th = threading.Thread(target=long); th.start()
    time.sleep(0.5)
    run_id = next(iter(env.gw.scheduler.running))
    th2_res = {}
    th2 = threading.Thread(target=lambda: th2_res.update(r=post(env, "opencode2", msg("q NAME:queued"))))
    th2.start(); time.sleep(0.4)
    q_id = env.gw.scheduler.queue[0].id
    assert requests.post(f"{env.url}/api/tasks/{q_id}/cancel", headers=H("opencode")).status_code == 404         # not the owner
    assert requests.get(f"{env.url}/api/tasks/{run_id}", headers=H("opencode2")).status_code == 404
    c = requests.post(f"{env.url}/api/tasks/{run_id}/cancel", headers=H("opencode")).json()
    assert c["cancel_requested"] and c["state"] == "cancelled" and c["backend_stop"]["backend_confirmed_idle"]
    assert "run" in env.fb.cancelled
    th.join(10); th2.join(10)
    assert res["r"].status_code == 499 or res["r"].status_code >= 400
    assert th2_res["r"].status_code == 200                    # queued task ran after the cancelled one released the slot
    wait_idle(env)


def test_priority_order_end_to_end(env):
    env.fb.started.clear()
    th = threading.Thread(target=lambda: post(env, "opencode", msg("blocker NAME:blocker SLEEP:1.0"))); th.start(); time.sleep(0.3)
    ths = []
    for name, cl, kind in (("patrol", "camera1", "patrol"), ("coding", "opencode2", None), ("event", "camera2", "event"), ("batch", "batch", "batch")):
        t = threading.Thread(target=lambda n=name, c=cl, k=kind: post(env, c, msg(f"x NAME:{n} SLEEP:0.2"), headers={"X-Task-Kind": k} if k else {})); t.start(); ths.append(t); time.sleep(0.05)
    th.join(); [t.join() for t in ths]
    assert env.fb.started == ["blocker", "coding", "event", "patrol", "batch"], env.fb.started
    wait_idle(env)


def test_queue_full_returns_429_with_retry_after(env):
    s = env.gw.scheduler; old = s.max_queue; s.max_queue = 1
    try:
        th = threading.Thread(target=lambda: post(env, "opencode", msg("b NAME:b0 SLEEP:1.5"))); th.start(); time.sleep(0.3)
        t1 = threading.Thread(target=lambda: post(env, "opencode", msg("b NAME:b1 SLEEP:0.1"))); t1.start(); time.sleep(0.2)
        # P0 may exceed the soft limit by 16; background must not
        r = post(env, "camera1", msg("x NAME:late"), headers={"X-Task-Kind": "patrol"})
        assert r.status_code == 429 and r.headers["Retry-After"] and r.json()["error"]["code"] == "queue_full"
        th.join(); t1.join()
    finally:
        s.max_queue = old
    wait_idle(env)


def test_session_and_task_isolation(env):
    post(env, "opencode", msg("secret-a NAME:iso1"), headers={"X-Session-Id": "shared-id"})
    post(env, "opencode2", msg("secret-b NAME:iso2"), headers={"X-Session-Id": "shared-id"})
    a = requests.get(env.url + "/api/sessions", headers=H("opencode")).json()["sessions"]
    b = requests.get(env.url + "/api/sessions", headers=H("opencode2")).json()["sessions"]
    assert all(s["client"] == "opencode" for s in a) and all(s["client"] == "opencode2" for s in b)
    assert {s["session_id"] for s in a} >= {"shared-id"} and {s["session_id"] for s in b} >= {"shared-id"}
    admin = requests.get(env.url + "/api/sessions", headers=H("admin")).json()["sessions"]
    assert {s["client"] for s in admin} >= {"opencode", "opencode2"}
    assert "secret" not in json.dumps(admin)
    q = requests.get(env.url + "/api/queue", headers=H("opencode2")).json()
    assert all(t["client"] == "opencode2" for t in q["queued"] + q["running"])
    # stateless classes never receive continuity or cache reuse
    env.fb.bodies.clear()
    r1 = post(env, "camera1", msg("same NAME:st"), headers={"X-Task-Kind": "patrol", "X-Session-Id": "mine"}); r2 = post(env, "camera1", msg("same2 NAME:st2"), headers={"X-Task-Kind": "patrol", "X-Session-Id": "mine"})
    assert r1.headers["X-Session-Id"] != r2.headers["X-Session-Id"] != "mine" and all(b["cache_prompt"] is False for b in env.fb.bodies)


def test_secrets_and_prompts_not_logged(env, caplog):
    import logging
    caplog.set_level(logging.DEBUG)
    post(env, "opencode", msg("PROMPT-CANARY-12345 NAME:log"))
    wait_idle(env)
    txt = "\n".join(r.getMessage() for r in caplog.records)
    assert "PROMPT-CANARY-12345" not in txt and KEYS["opencode"] not in txt


def test_admin_endpoints_require_admin_and_params_bounded(env):
    assert requests.get(env.url + "/api/config", headers=H("opencode")).status_code == 403
    assert "key_sha256" not in requests.get(env.url + "/api/config", headers=H("admin")).text
    assert requests.patch(env.url + "/api/admin/params", json={"max_queue": 100000}, headers=H("admin")).status_code == 422
    r = requests.patch(env.url + "/api/admin/params", json={"client_rpm": {"camera1": 100}}, headers=H("admin")); assert r.status_code == 200
    assert env.cfg["clients"]["camera1"]["rpm"] == 100; env.cfg["clients"]["camera1"]["rpm"] = 600
    assert requests.get(env.url + "/api/gpu", headers=H("opencode")).status_code == 200
    assert b"gateway_requests_total" in requests.get(env.url + "/metrics", headers=H("opencode")).content


def test_background_pause_resume(env):
    r = requests.post(env.url + "/api/admin/background/pause", headers=H("admin")); assert r.json()["background_paused"] == "manual"
    r = post(env, "camera1", msg("x NAME:p"), headers={"X-Task-Kind": "patrol"}); assert r.status_code == 503 and r.json()["error"]["code"] == "background_paused"
    assert post(env, "opencode", msg("y NAME:p0")).status_code == 200
    requests.post(env.url + "/api/admin/background/resume", headers=H("admin"))
    assert post(env, "camera1", msg("x NAME:p2"), headers={"X-Task-Kind": "patrol"}).status_code == 200
    wait_idle(env)


def test_frame_with_undecodable_image_is_rejected_at_the_door(env):
    for bad in ("%%%%", base64.b64encode(b"not an image").decode()):
        r = requests.post(env.url + "/api/vision/frames", json={"source_id": "camx", "image": bad}, headers=H("camera1"))
        assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_image"


def test_vision_frames_motion_gate_and_anomaly_confirmation(env):
    def send(c, img, **kw):
        return requests.post(env.url + "/api/vision/frames", json={"source_id": "cam", "image": img, **kw}, headers=H(c))
    f1 = png(noise=False)
    r = send("camera1", f1); assert r.status_code == 202 and r.json()["priority"] == "P2"
    tid = r.json()["task_id"]
    for _ in range(100):
        t = requests.get(f"{env.url}/api/tasks/{tid}", headers=H("camera1")).json()
        if t["state"] in ("done", "failed"): break
        time.sleep(0.1)
    assert t["state"] == "done" and t["meta"]["result"]["anomaly"] is False
    r = send("camera1", f1); assert r.status_code == 200 and r.json()["reason"] == "no_motion"                       # identical frame -> skipped, no GPU work
    env.fb.anomaly = True
    ids = []
    for i, col in enumerate(((0, 0, 255), (255, 255, 0))):                                                           # two anomalous, changed frames -> confirmed
        r = send("camera1", png(color=col), force=True); assert r.status_code == 202, r.text; ids.append(r.json()["task_id"]); time.sleep(0.6)
    wait_idle(env, 10)
    ev = requests.get(env.url + "/api/events", headers=H("camera1")).json()["events"]
    env.fb.anomaly = False
    assert ev and ev[-1]["action"].startswith("notify_only") and ev[-1]["source"] == "cam"
    assert requests.get(env.url + "/api/events", headers=H("camera2")).json()["events"] == []                          # other camera sees nothing
    assert send("opencode", f1).status_code == 403


def test_latest_frame_wins_and_stale_frames_expire(env):
    th = threading.Thread(target=lambda: post(env, "opencode", msg("blk NAME:blk SLEEP:1.5"))); th.start(); time.sleep(0.3)
    ids = []
    for col in ((1, 2, 3), (200, 10, 10), (10, 200, 10)):
        r = requests.post(env.url + "/api/vision/frames", json={"source_id": "cam9", "image": png(color=col), "force": True, "ttl_s": 1}, headers=H("camera1")); assert r.status_code == 202
        ids.append(r.json()["task_id"]); time.sleep(0.05)
    states = [env.gw.scheduler.tasks[i].state for i in ids]
    assert states[:2] == ["cancelled", "cancelled"] and env.gw.scheduler.tasks[ids[0]].cancel_reason == "superseded"
    th.join()
    time.sleep(0.5)
    assert env.gw.scheduler.tasks[ids[2]].state in ("expired", "done", "queued", "running")
    wait_idle(env, 10)
    assert env.gw.scheduler.tasks[ids[2]].state == "expired"          # held behind interactive work past its 1 s TTL
    assert env.gw.scheduler.tasks[ids[2]].error["code"] == "stale_task"


def test_oom_error_pauses_background_but_not_interactive(env):
    r = post(env, "opencode", msg("OOM please"))
    assert r.status_code == 502 and r.json()["error"]["upstream_status"] == 500
    r = post(env, "camera1", msg("x NAME:afteroom"), headers={"X-Task-Kind": "patrol"})
    assert r.status_code == 503 and r.json()["error"]["code"] in ("oom", "background_paused")
    assert post(env, "opencode", msg("still works NAME:ok")).status_code == 200
    env.gw.resources.oom_events.clear()
    assert post(env, "camera1", msg("x NAME:recovered"), headers={"X-Task-Kind": "patrol"}).status_code == 200


def test_backend_down_is_reported_and_recovers(env):
    env.fb.stop()
    time.sleep(1.5)
    assert requests.get(env.url + "/health").status_code == 503
    r = post(env, "opencode", msg("x")); assert r.status_code == 503 and r.json()["error"]["code"] == "backend_unhealthy"
    assert env.gw.scheduler.snapshot()["queue_length"] == 0
    env.fb.start()
    # port changes on restart: re-point backend
    env.gw.registry.backends[0].client._base_url = __import__("httpx").URL(env.fb.url)
    time.sleep(1.5)
    assert requests.get(env.url + "/health").status_code == 200
    assert post(env, "opencode", msg("back NAME:back")).status_code == 200
