import threading, time
import numpy as np
import pytest
from camera_audio_bridge.camera_mcp_client import CameraMCPClient
from camera_audio_bridge.camera_speaker_provider import CameraSpeakerProvider
from camera_audio_bridge.segment_scheduler import SegmentScheduler, FRAME_SAMPLES
from .mock_camera import MockCamera, start, TOKEN


@pytest.fixture
def env(tmp_path):
    tf = tmp_path / "tok"; tf.write_text(TOKEN)
    cam = MockCamera(speed=20.0); srv, url = start(cam)
    mk = lambda: CameraSpeakerProvider(CameraMCPClient(url, str(tf), backoff_s=0.01), poll_interval_s=0.005)
    yield cam, mk
    srv.shutdown()


def tone(n_frames):
    t = np.arange(n_frames * FRAME_SAMPLES) / 24000
    x = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    return [x[i:i + FRAME_SAMPLES] for i in range(0, len(x), FRAME_SAMPLES)]


def test_fifo_aggregation_and_limits(env):
    cam, mk = env
    s = SegmentScheduler(mk(), mk(), aggregation_ms=800, max_prefetch=2)
    s.start()
    for f in tone(50): assert s.push_frame(f, timeout=5)          # 4 s
    m = s.finish()
    assert [c.outcome for c in m.clips] == ["completed"] * 5
    assert all(abs(c.dur_ms - 800) < 1 for c in m.clips)
    assert m.max_outstanding <= 2 and cam.counters["completed"] == 5 and cam.play_calls == 5
    assert m.dropped_clips == 0


def test_tail_clip_and_frame_accounting(env):
    cam, mk = env
    s = SegmentScheduler(mk(), mk(), aggregation_ms=400); s.start()
    for f in tone(7): s.push_frame(f, timeout=5)                  # 560 ms -> 400 + 160
    m = s.finish()
    assert [round(c.dur_ms) for c in m.clips] == [400, 160]


def test_backpressure_bounded_buffer(env):
    cam, mk = env
    cam.speed = 0.5                                              # slow playback -> queues fill
    s = SegmentScheduler(mk(), mk(), aggregation_ms=400, max_prefetch=1, buffer_max_ms=800)
    s.start()
    refused = sum(not s.push_frame(f, timeout=0.05) for f in tone(40))
    assert refused > 0 and s.m.max_outstanding <= 1
    s.cancel(); s.finish()


def test_cancel_stops_and_submits_nothing_more(env):
    cam, mk = env
    cam.speed = 1.0
    s = SegmentScheduler(mk(), mk(), aggregation_ms=800, max_prefetch=2); s.start()
    for f in tone(40): s.push_frame(f, timeout=5)
    time.sleep(1.2)
    plays = cam.play_calls
    s.cancel()
    time.sleep(1.5)
    assert cam.counters["stopped"] == 1 and cam.state == "idle"
    assert cam.play_calls == plays                               # no leftover clip submitted
    s.push_frame(tone(1)[0]); s.finish()
    assert s.m.stale_dropped >= 0


def test_new_session_does_not_play_old_audio(env):
    cam, mk = env
    cam.speed = 1.0
    s = SegmentScheduler(mk(), mk(), aggregation_ms=800, max_prefetch=2); s.start()
    for f in tone(30): s.push_frame(f, timeout=5)
    time.sleep(0.5); s.cancel()
    before = cam.play_calls
    new = tone(10)                                              # 800 ms = exactly one clip
    for f in new: s.push_frame(f, timeout=5)
    s.finish()
    assert cam.play_calls == before + 1


def test_never_concurrent_play(env):
    cam, mk = env
    orig = cam.tool; overlap = []
    def spy(name, args):
        if name == "play_audio" and cam.state == "playing": overlap.append(1)
        return orig(name, args)
    cam.tool = spy
    s = SegmentScheduler(mk(), mk(), aggregation_ms=400); s.start()
    for f in tone(30): s.push_frame(f, timeout=5)
    s.finish(); assert not overlap


def test_upload_failure_drops_clip_and_continues(env):
    cam, mk = env
    cam.fail_upload = 3                                          # first clip: 1 try + 2 retries all fail
    s = SegmentScheduler(mk(), mk(), aggregation_ms=400); s.start()
    for f in tone(10): s.push_frame(f, timeout=5)
    m = s.finish()
    assert m.upload_failures == 1 and m.dropped_clips == 1 and len(m.clips) == 1 and any(c.outcome == "completed" for c in m.clips)
