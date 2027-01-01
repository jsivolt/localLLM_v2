import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from camera_audio_bridge.audio_codec import StatefulResampler8to16, alaw_to_float16k, alaw_encode
from camera_audio_bridge.audio_stream_parser import AStreamParser
from camera_audio_bridge.camera_microphone_provider import CameraMicrophoneProvider, StreamConflict
from camera_audio_bridge.session_state import InvalidTransition, SessionState, State


def rec(t, flags, epoch, seq, payload, ms=0):
    return struct.pack("<HBBHHIIII", 0x5AA5, t, flags, epoch, len(payload), seq, ms, seq * 40000, 30) + payload


def data(epoch, seq, flags=0, tone=True):
    n = np.arange(320) + seq * 320
    pcm = (8000 * np.sin(2 * np.pi * 440 * n / 8000)).astype(np.int16)
    return rec(1, flags, epoch, seq, alaw_encode(pcm) if tone else b"\xd5" * 320)


HELLO = rec(2, 0, 1, 0, bytes([1, 1, 1, 0, 0x40, 0x1F, 0x40, 1]))
PAUSED = lambda e: rec(2, 0, e, 0, bytes([2, 3, 0, 0, 0, 0, 0, 0]))
RESUMED = lambda e: rec(2, 2, e, 0, bytes([3, 3, 62, 0]) + struct.pack("<I", 2465))


def test_parser_any_chunking():
    stream = HELLO + b"".join(data(1, i) for i in range(10))
    for step in (1, 7, 24, 343, 344, 1000):
        p, out = AStreamParser(), []
        for i in range(0, len(stream), step):
            out += p.feed(stream[i:i + step])
        assert [r.seq for r in out if r.type == 1] == list(range(10)) and len(out) == 11


def test_parser_resync_and_bounded():
    p = AStreamParser()
    out = p.feed(b"\x00garbage" + data(1, 5) + data(1, 6))
    assert [r.seq for r in out] == [5, 6] and p.resync_bytes > 0
    p.feed(b"\xff" * 200000)
    assert len(p._buf) <= 65536


def test_resampler_chunked_equals_oneshot_and_length():
    a = np.random.default_rng(0).integers(0, 256, 3200, dtype=np.uint8).tobytes()
    one = alaw_to_float16k(StatefulResampler8to16(), a)
    rs, parts = StatefulResampler8to16(), []
    for i in range(0, len(a), 320):
        parts.append(alaw_to_float16k(rs, a[i:i + 320]))
    assert len(one) == 6400 and np.allclose(np.concatenate(parts), one, atol=1e-6)


class FakeClient:
    base_url = "http://127.0.0.1"
    connect_timeout_s = 2

    def __init__(self, active=False):
        self.active, self.calls = active, []

    def auth_headers(self):
        return {}

    def call_tool(self, name, args=None, retries=None):
        self.calls.append(name)
        if name == "get_audio_stream_status":
            return {"stream_active": self.active, "stream_id": "s1"}
        if name == "get_audio_status":
            return {"service_state": "IDLE"}
        if name == "start_audio_stream":
            self.active = True
            return {"stream_id": "s1", "audio_stream_url": self.url}
        if name == "stop_audio_stream":
            self.active = False
        return {}


def serve(script):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for item in script:
                if isinstance(item, float):
                    time.sleep(item)
                    continue
                self.wfile.write(b"%x\r\n" % len(item) + item + b"\r\n")
                self.wfile.flush()
            time.sleep(0.3)
            self.wfile.write(b"0\r\n\r\n")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def run_provider(script, **kw):
    srv = serve(script)
    c = FakeClient()
    c.url = f"http://127.0.0.1:{srv.server_address[1]}/audio/stream/s1"
    m = CameraMicrophoneProvider(c, auto_reconnect=False, **kw)
    m.start()
    evs = [e for e in m.frames(timeout=2.0)]
    m.stop()
    srv.shutdown()
    return m, evs, c


def test_blocks_pause_epoch_reset():
    script = [HELLO] + [data(1, i) for i in range(20)] + [PAUSED(1), 0.1, RESUMED(2)] + \
             [data(2, 100 + i, 3 if i == 0 else 0) for i in range(20)]
    m, evs, c = run_provider(script)
    kinds = [e.kind for e in evs]
    assert kinds.count("audio") == 4            # 2 blocks before the pause, 2 after (state reset at the epoch change)
    assert "paused" in kinds and "resumed" in kinds
    assert all(len(e.pcm) == 6400 for e in evs if e.kind == "audio")
    s = m.stats()
    assert s["unexplained_gap_frames"] == 0 and s["epoch_changes"] == 1 and s["paused_markers"] == 1
    assert len(m.resume_log) == 1 and "stop_audio_stream" in c.calls


def test_unexplained_gap_detected_and_not_concatenated():
    script = [HELLO] + [data(1, i) for i in range(5)] + [data(1, 9 + i) for i in range(10)]
    m, evs, _ = run_provider(script)
    assert m.stats()["unexplained_gap_frames"] == 4
    assert [e.kind for e in evs].count("audio") == 1


def test_foreign_stream_not_taken_over():
    c = FakeClient(active=True)
    c.url = "x"
    with pytest.raises(StreamConflict):
        CameraMicrophoneProvider(c).start()
    assert "start_audio_stream" not in c.calls and "stop_audio_stream" not in c.calls


def test_state_machine():
    s = SessionState()
    for st in (State.LISTENING, State.RESPONDING, State.PLAYING, State.RESUMING, State.LISTENING):
        s.to(st)
    assert not s.discard_mic()
    with pytest.raises(InvalidTransition):
        s.to(State.RESUMING)
    s.to(State.STOPPED)
    with pytest.raises(InvalidTransition):
        s.to(State.LISTENING)
