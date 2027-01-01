"""A6.3A live part 2: long speech in <=10 s clips, stop test, HTTP/MCP failure recovery."""
import json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf
LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB))
from camera_audio_bridge.audio_codec import StatefulResampler24to8, encode_chunk, float_to_int16
from camera_audio_bridge.camera_mcp_client import CameraMCPClient, CameraMCPError
from camera_audio_bridge.camera_speaker_provider import CameraSpeakerProvider
cl = CameraMCPClient("http://192.168.1.137:8766", "~/.mcp/mjsxj02cm"); p = CameraSpeakerProvider(cl)
out = {}
def ss(): return cl.call_tool("get_audio_stream_status")
out["before"] = dict(vol=p.get_volume(), c=p.get_status().raw["playback_counters"], mono=ss()["camera_mono_ms"], stream=ss()["state"])

# 1) long speech: one stateful resampler across the whole utterance, cut into <=8 s clips (A-law bytes, 8 kB/s)
long = {}
for lang in ("ch", "en"):
    x, _ = sf.read(LAB / f"a63_audio/long_{lang}.wav", dtype="float32")
    rs = StatefulResampler24to8(); data = b""
    for i in range(0, len(x), 1920): data += encode_chunk(rs, x[i:i + 1920])
    data += encode_chunk(rs, np.zeros(0), final=True)
    segs = [data[i:i + 64000] for i in range(0, len(data), 64000)]   # 8 s
    res = []
    for s in segs:
        c = p.upload_audio(s); r = p.play_and_wait(c.clip_id)
        res.append(dict(ms=c.duration_ms, outcome=r.outcome, wait_ms=round(r.wait_ms), overhead=round(r.completion_overhead_ms)))
    long[lang] = dict(total_bytes=len(data), total_s=len(data) / 8000, segs=res)
    print(lang, long[lang], flush=True)
out["long"] = long

# 2) stop test
stop = []
for i in range(3):
    x, _ = sf.read(LAB / "a63_audio/long_en.wav", dtype="float32")
    rs = StatefulResampler24to8(); d = b"".join(encode_chunk(rs, x[j:j + 1920]) for j in range(0, 6 * 1920 * 5, 1920))
    c = p.upload_audio(d); p.play_audio(c.clip_id); time.sleep(1.0 + 0.3 * i)
    assert p.get_status().playing
    req, idle = p.stop_and_confirm()
    st = p.get_status()
    stop.append(dict(req_ms=round(req, 1), until_idle_ms=round(idle, 1), stopped=st.stopped, playing=st.playing, service=st.service_state))
    print(stop[-1], flush=True); time.sleep(1.0)
out["stop"] = stop

# 3) failure recovery
rec = {}
try:  # HTTP upload failure: wrong token file -> 401, then good upload
    import tempfile, os
    tf = tempfile.NamedTemporaryFile("w", delete=False); tf.write("x" * 48); tf.close()
    bad = CameraMCPClient("http://192.168.1.137:8766", tf.name, retries=0); os.unlink(tf.name) if False else None
    try: bad.upload(b"\xd5" * 800); rec["http_fail"] = "NOT RAISED"
    except CameraMCPError as e: rec["http_fail"] = str(e)
    os.unlink(tf.name)
except Exception as e: rec["http_fail"] = "ERR " + type(e).__name__
try:  # unreachable port -> connect failure, retries exhausted
    dead = CameraMCPClient("http://192.168.1.137:9", "~/.mcp/mjsxj02cm", retries=1, connect_timeout_s=1, backoff_s=0.1)
    try: dead.upload(b"\xd5" * 800)
    except CameraMCPError as e: rec["http_unreachable"] = f"{e} retryable={e.retryable}"
except Exception as e: rec["http_unreachable"] = "ERR " + type(e).__name__
try:  # oversize rejected locally (never hits the camera)
    p.upload_audio(b"\xd5" * 90000); rec["oversize"] = "NOT RAISED"
except Exception as e: rec["oversize"] = f"{type(e).__name__}: {e}"
try:  # MCP failure: unknown clip id (tool-level error), then a normal playback
    p.play_audio("0123456789abcdef"); rec["mcp_fail"] = "NOT RAISED"
except CameraMCPError as e: rec["mcp_fail"] = str(e)[:200]
try:  # MCP transport failure: bad path
    dead = CameraMCPClient("http://192.168.1.137:9", "~/.mcp/mjsxj02cm", retries=0, connect_timeout_s=1)
    dead.call_tool("get_audio_status")
except CameraMCPError as e: rec["mcp_transport"] = f"{e} retryable={e.retryable}"
r = p.speak_alaw(encode_chunk(StatefulResampler24to8(), sf.read(LAB / "a63_audio/en_00.wav", dtype="float32")[0], final=True))
rec["recovered_playback"] = r.outcome
out["recovery"] = rec; print(rec, flush=True)
st = p.get_status(); s2 = ss()
out["after"] = dict(vol=st.volume_percent, counters=st.raw["playback_counters"], clips=st.clips_count, service=st.service_state,
                    mono=s2["camera_mono_ms"], stream=s2["state"], last_error=st.last_error, helper_restarts=s2["helper"]["restarts_in_window"],
                    last_helper=st.raw.get("last_playback_helper"))
print(out["after"]); json.dump(out, open(LAB / "results/a63a_live2.json", "w"), indent=1, default=str)
