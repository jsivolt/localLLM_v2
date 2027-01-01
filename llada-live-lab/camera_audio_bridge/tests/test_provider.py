import pytest
from camera_audio_bridge.camera_mcp_client import CameraMCPClient, CameraMCPError
from camera_audio_bridge.camera_speaker_provider import CameraSpeakerProvider
from .mock_camera import MockCamera, start, TOKEN


@pytest.fixture
def env(tmp_path):
    tf = tmp_path / "tok"; tf.write_text(TOKEN + "\n")
    cam = MockCamera(); srv, url = start(cam)
    cl = CameraMCPClient(url, str(tf), backoff_s=0.01)
    yield cam, cl, CameraSpeakerProvider(cl, poll_interval_s=0.005)
    srv.shutdown()


A = b"\xd5" * 8000  # 1 s


def test_speak_confirms_completion_from_state(env):
    cam, cl, p = env
    r = p.speak_alaw(A)
    assert r.ok and r.outcome == "completed" and cam.counters["completed"] == 1 and cam.volume == 30


def test_upload_retry_recovers_and_exhaustion_raises(env):
    cam, cl, p = env
    cam.fail_upload = 1
    assert p.upload_audio(A).clip_id
    cam.fail_upload = 99
    with pytest.raises(CameraMCPError): p.upload_audio(A)


def test_mcp_failure_not_blindly_retried_for_play(env):
    cam, cl, p = env
    c = p.upload_audio(A)
    cam.fail_mcp = 1  # get_audio_status baseline is retried and consumes it
    p.play_audio(c.clip_id)
    assert cam.play_calls == 1
    cam.fail_mcp = 0


def test_lost_play_reply_resolved_by_status(env):
    cam, cl, p = env
    c = p.upload_audio(A); cam.drop_play_reply = True
    with pytest.raises(CameraMCPError): p.play_audio(c.clip_id)
    r = p.wait_playback_complete(c.clip_id, 1000)
    assert r.outcome == "completed" and cam.play_calls == 1


def test_stop_and_timeout(env):
    cam, cl, p = env
    cam.speed = 0.01
    c = p.upload_audio(A); p.play_audio(c.clip_id)
    assert p.get_status().playing
    p.stop_and_confirm()
    r = p.wait_playback_complete(c.clip_id, 1000, timeout_s=0.5)
    assert r.outcome == "stopped"


def test_auth_failure_has_no_token_in_error(env, tmp_path):
    cam, cl, p = env
    bad = tmp_path / "bad"; bad.write_text("wrong-secret")
    c2 = CameraMCPClient(cl.base_url, str(bad))
    with pytest.raises(CameraMCPError) as e: c2.list_tools()
    assert "wrong-secret" not in str(e.value) and "wrong-secret" not in repr(c2)


def test_oversize_rejected_before_network(env):
    cam, cl, p = env
    with pytest.raises(ValueError): p.upload_audio(b"\xd5" * 80001)
    assert not cam.clips


@pytest.mark.skipif(not __import__("os").environ.get("CAMERA_LIVE"), reason="set CAMERA_LIVE=1 for live camera tests")
def test_live_readonly():
    cl = CameraMCPClient("http://192.168.1.137:8766", "~/.mcp/mjsxj02cm")
    p = CameraSpeakerProvider(cl)
    assert p.get_status().volume_percent is not None
