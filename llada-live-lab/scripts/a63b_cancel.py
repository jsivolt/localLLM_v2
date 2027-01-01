"""A6.3B live benchmark: live Talker frames -> SegmentScheduler -> real camera. 10 trials per aggregation length."""
import json, sys, time, statistics as S
from pathlib import Path
LAB = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(LAB), str(LAB / "repo/gguf"), str(LAB / "repo/hf")]
from speech import Talker
from camera_audio_bridge.camera_mcp_client import CameraMCPClient
from camera_audio_bridge.camera_speaker_provider import CameraSpeakerProvider
from camera_audio_bridge.segment_scheduler import SegmentScheduler
URL, TOK = "http://192.168.1.137:8766", "~/.mcp/mjsxj02cm"
ALL = []
def mk():
    c = CameraMCPClient(URL, TOK); ALL.append(c); return CameraSpeakerProvider(c, poll_interval_s=0.03)
UP, PL = mk(), mk()
ctl = mk()
T = {"chinese": "我是LLaDA-Live，您好！我是您的出行助手。今天可以帮您查询航班、订票和行程安排。",
     "english": "Hello, I am LLaDA Live, your travel assistant. Today I can help you look up flights, book tickets and plan your itinerary."}
tk = Talker(LAB / "models/LLaDA3.0-Live-GGUF", "CUDA0", 6, "Q5_0", 256); tk.prewarm()
def cam():
    s = ctl.client.call_tool("get_audio_stream_status"); st = ctl.get_status()
    return dict(mono=s["camera_mono_ms"], vol=st.volume_percent, c=st.raw["playback_counters"], clips=st.clips_count, stream=s["state"],
                pauses=s["playback_pauses"], helper_restarts=s["helper"]["restarts_in_window"], last_error=st.last_error)
def pct(v, q): v = sorted(v); return v[min(len(v) - 1, int(round(q / 100 * (len(v) - 1))))] if v else None

out = {"start": cam()}
canc = []
for i in range(10):
    lang = ["chinese", "english"][i % 2]
    s = SegmentScheduler(UP, PL, aggregation_ms=800, max_prefetch=2); s.start()
    for k, pcm in enumerate(tk.synthesize_stream(iter([T[lang]]), language=lang)):
        s.push_frame(pcm)
        if k == 25: break
    time.sleep(0.8 + 0.1 * i)
    was_playing = ctl.get_status().playing
    t = time.perf_counter(); s.cancel(); t_cancel = (time.perf_counter() - t) * 1000
    s.finish(10)
    t = time.perf_counter()
    while ctl.get_status().playing: time.sleep(0.03)
    t_idle = (time.perf_counter() - t) * 1000
    c1 = ctl.get_status().raw["playback_counters"]
    time.sleep(3.0)                               # any late submission of old-session audio would show up here
    c2 = ctl.get_status().raw["playback_counters"]
    new = SegmentScheduler(UP, PL, aggregation_ms=800); new.start()
    for pcm in tk.synthesize_stream(iter(["Okay."]), language="english"): new.push_frame(pcm)
    nm = new.finish(); c3 = ctl.get_status().raw["playback_counters"]
    canc.append(dict(was_playing=was_playing, cancel_req_ms=round(t_cancel, 1), until_idle_ms=round(t_idle, 1),
                     leaked_plays_after_cancel=c2["started"] - c1["started"], new_session_plays=c3["started"] - c2["started"],
                     new_session_clips=len(nm.clips), stale_dropped=s.m.stale_dropped, old_dropped=s.m.dropped_clips))
    print("cancel", canc[-1], flush=True); time.sleep(1.0)
out["errors"] = [(round(t, 2), pth, m) for c in ALL for (t, pth, m) in c.errors]; print("ERRORS", out["errors"][:20]); out["cancel"] = canc; out["end"] = cam(); print("end", out["end"])
json.dump(out, open(LAB / "results/a63b_cancel.json", "w"), indent=1, default=str)
