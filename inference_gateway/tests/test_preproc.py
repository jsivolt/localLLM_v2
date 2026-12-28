"""Phase O3: CPU frame pre-processor (unit) and its wiring into /api/vision/frames (fake backend, real sockets)."""
import base64, io, os, socket, tempfile, threading, time
import numpy as np, pytest, requests, uvicorn
from PIL import Image, ImageDraw

from inference_gateway import frame_preproc as fp
from inference_gateway.app import create_app
from inference_gateway.config import Config, hash_key
from inference_gateway.tests.fake_backend import FakeBackend


def scene(box=None, gain=1.0, noise=0.0, seed=0, size=(640, 360)):
    im = Image.new("RGB", size, (200, 190, 170)); d = ImageDraw.Draw(im)
    d.rectangle([100, 120, 220, 330], fill=(60, 80, 140)); d.rectangle([400, 200, 520, 330], fill=(110, 75, 45))
    if box:
        d.rectangle(box, fill=(220, 40, 40))
    a = np.asarray(im, dtype=np.float32) * gain
    if noise:
        a = a + np.random.default_rng(seed).normal(0, noise, a.shape[:2] + (1,))
    b = io.BytesIO(); Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(b, "JPEG", quality=85); return b.getvalue()


K = ("c", "s")


def feed(pp, frames, t0=1000.0, dt=5.0, commit=True):
    out = []
    for i, f in enumerate(frames):
        d = pp.decide(K, f, now=t0 + i * dt)
        if d.analyse and commit:
            pp.commit(K, d.token)
        out.append(d)
    return out


def test_static_noise_and_lighting_drift_are_filtered_but_keyframes_are_forced():
    pp = fp.FramePreprocessor({"max_skip_s": 60})
    d = feed(pp, [scene(noise=6, seed=i, gain=1 - 0.004 * i) for i in range(40)])
    assert d[0].reason == "first_frame"
    kinds = {x.reason for x in d[1:] if x.analyse}
    assert kinds <= {"periodic_keyframe"}, kinds
    ana = [i for i, x in enumerate(d) if x.analyse]
    assert max(b - a for a, b in zip(ana, ana[1:])) * 5 <= 60 + 5          # never filtered for more than max_skip_s
    assert sum(x.reason == "lighting_only" or x.reason in ("duplicate", "no_motion") for x in d) >= 25


def test_motion_is_analysed_and_small_persistent_object_is_not_filtered_forever():
    pp = fp.FramePreprocessor({"max_skip_s": 600})
    frames = [scene(seed=i, noise=2) for i in range(6)] + [scene(box=[300, 150, 330, 170], seed=i, noise=2) for i in range(6, 14)]   # 30x20 px object, 0.3 % of the frame
    d = feed(pp, frames)
    assert not any(x.analyse for x in d[1:6])
    first = next(i for i, x in enumerate(d) if i >= 6 and x.analyse)
    assert first - 6 <= 4 and d[first].reason in ("motion", "persistent_change") and d[first].bbox


def test_reference_only_advances_when_analysis_completes():
    pp = fp.FramePreprocessor({"max_skip_s": 600})
    base = scene(); d0 = pp.decide(K, base, now=0); pp.commit(K, d0.token)
    moved = scene(box=[300, 100, 420, 220])
    d1 = pp.decide(K, moved, now=5); assert d1.analyse
    pp.abort(K, d1.token)                                              # superseded / expired / failed: reference unchanged
    d2 = pp.decide(K, moved, now=10); assert d2.analyse and d2.reason in ("motion", "scene_change")
    pp.commit(K, d2.token)
    d3 = pp.decide(K, moved, now=15); assert not d3.analyse


def test_large_sudden_change_is_flagged_suspect_by_cpu_alone_and_clock_overlay_is_ignored():
    pp = fp.FramePreprocessor({"max_skip_s": 600})
    d = feed(pp, [scene(), scene(box=[50, 40, 600, 330])])
    assert d[1].suspect and d[1].reason == "scene_change"
    pp2 = fp.FramePreprocessor({"max_skip_s": 600})
    def clock(i):
        im = Image.open(io.BytesIO(scene())); ImageDraw.Draw(im).text((10, 5), f"14:22:{i:02d}" * 3, fill=(255, 255, 255)); b = io.BytesIO(); im.save(b, "JPEG", quality=85); return b.getvalue()
    d = feed(pp2, [clock(i) for i in range(10)])
    assert not any(x.analyse for x in d[1:])


def test_shrink_limits_long_edge():
    big = scene(size=(2560, 1440)); nb, mime, changed = fp.shrink(big, 1280)
    assert changed and Image.open(io.BytesIO(nb)).size == (1280, 720)
    small = scene(); assert fp.shrink(small, 1280)[2] is False


# ------------------------------------------------------------------ wiring
KEY = "test-camera-key-0123456789abcdef"


@pytest.fixture(scope="module")
def env():
    fb = FakeBackend(slots=1).start(); tmp = tempfile.mkdtemp()
    ov = {"backends": [{"id": "fake", "url": fb.url, "capabilities": ["text", "vision", "video"], "model": "fake"}],
          "clients": {"cam": {"class": "camera", "key_sha256": hash_key(KEY), "rpm": 600}},
          "history": {"sqlite_path": os.path.join(tmp, "h.sqlite"), "sample_interval_s": 1.0},
          "resources": {"backend_health_interval_s": 0.3, "min_free_vram_mib_background": 0, "min_free_vram_mib": 0, "temp_warn_c": 200, "temp_pause_c": 201},
          "scheduler": {"interactive_grace_s": 0.0},
          "vision": {"preproc": {"enabled": True, "max_skip_s": 600, "max_side": 320}, "event_cooldown_s": 0.0}}
    cfg = Config.load(path="/nonexistent", overrides=ov); app = create_app(cfg)
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")); th = threading.Thread(target=server.run, daemon=True); th.start()
    for _ in range(100):
        if server.started: break
        time.sleep(0.05)
    time.sleep(0.5)
    class E: pass
    e = E(); e.url, e.gw, e.fb = f"http://127.0.0.1:{port}", app.state.gw, fb
    yield e
    server.should_exit = True; th.join(5); fb.stop()


def send(env, raw, **kw):
    return requests.post(env.url + "/api/vision/frames", json={"source_id": "c1", "image": base64.b64encode(raw).decode(), **kw}, headers={"Authorization": f"Bearer {KEY}"})


def wait_done(env, tid):
    for _ in range(100):
        t = env.gw.scheduler.tasks[tid]
        if t.state in ("done", "failed", "cancelled", "expired"):
            return t
        time.sleep(0.05)
    raise AssertionError("task not finished")


def test_frames_endpoint_filters_commits_and_flags_suspect(env):
    base = scene()
    r = send(env, base); assert r.status_code == 202 and r.json()["reason"] == "first_frame"
    wait_done(env, r.json()["task_id"]); time.sleep(0.1)
    r = send(env, base); assert r.status_code == 200 and r.json()["status"] == "skipped" and r.json()["suggested_next_s"]
    r = send(env, scene(box=[50, 40, 600, 330])); assert r.status_code == 202 and r.json()["suspect"] is True
    t = wait_done(env, r.json()["task_id"]); assert t.suspect and t.state == "done"
    st = requests.get(env.url + "/api/status", headers={"Authorization": f"Bearer {KEY}"}).json()
    assert st["preproc"]["sources"]["cam/c1"]["counts"]["skipped"] >= 1


def test_superseded_frame_does_not_become_the_reference(env):
    pp = env.gw.preproc; key = ("cam", "c9")
    d = pp.decide(key, scene(), now=time.time()); pp.commit(key, d.token)
    ref_t = pp.state(key).ref_t
    d = pp.decide(key, scene(box=[50, 40, 600, 330]), now=time.time() + 1); pp.abort(key, d.token)
    assert pp.state(key).ref_t == ref_t and not pp.state(key).pending
