"""A6.3A live validation against the real camera. Uses real Talker WAVs; never calls set_volume or stream start/stop."""
import json, sys, time, statistics as S
from pathlib import Path
import numpy as np, soundfile as sf
LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB))
from camera_audio_bridge.audio_codec import pcm24k_to_clip, StatefulResampler24to8, encode_chunk, float_to_int16
from camera_audio_bridge.camera_mcp_client import CameraMCPClient, CameraMCPError
from camera_audio_bridge.camera_speaker_provider import CameraSpeakerProvider
URL, TOK = "http://192.168.1.137:8766", "~/.mcp/mjsxj02cm"
cl = CameraMCPClient(URL, TOK); p = CameraSpeakerProvider(cl)
A = LAB / "a63_audio"; out = {"tests": {}}

def snap():
    st = p.get_status(); ss = cl.call_tool("get_audio_stream_status")
    return dict(volume=st.volume_percent, counters=dict(started=st.started, completed=st.completed, failed=st.failed, stopped=st.stopped),
                clips=st.clips_count, service=st.service_state, playback=st.playback_state,
                mono_ms=ss.get("camera_mono_ms"), pauses=ss.get("playback_pauses"), stream=ss.get("state"), stream_id=ss.get("stream_id"),
                helper=ss.get("helper"), frames=ss.get("frames"), client_drops=ss.get("client_drops"))
def load(n): x, sr = sf.read(A / f"{n}.wav", dtype="float32"); assert sr == 24000; return x

out["before"] = snap(); print("before", out["before"], flush=True)

def one(name):
    x = load(name); t0 = time.perf_counter(); clip = pcm24k_to_clip(x); conv = (time.perf_counter() - t0) * 1000
    c = p.upload_audio(clip.alaw); r = p.play_and_wait(c.clip_id)
    return dict(name=name, conv_ms=round(conv, 2), upload_ms=round(c.upload_ms, 1), play_req_ms=round(r.play_request_ms, 1), dur_ms=c.duration_ms,
                wait_ms=round(r.wait_ms, 1), overhead_ms=round(r.completion_overhead_ms, 1), outcome=r.outcome, polls=r.polls,
                clips_after=p.get_status().clips_count)
for grp in ("zh", "en"):
    res = []
    for i in range(10):
        r = one(f"{grp}_{i:02d}"); res.append(r); print(r, flush=True); time.sleep(0.5)
    out["tests"][grp] = res
out["after_short"] = snap(); print("after_short", out["after_short"], flush=True)
json.dump(out, open(LAB / "results/a63a_live.json", "w"), indent=1, default=str)
