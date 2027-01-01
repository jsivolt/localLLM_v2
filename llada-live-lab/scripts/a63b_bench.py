"""A6.3B live benchmark: live Talker frames -> SegmentScheduler -> real camera. 10 trials per aggregation length."""
import json, sys, time, statistics as S
from pathlib import Path
LAB = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(LAB), str(LAB / "repo/gguf"), str(LAB / "repo/hf")]
from speech import Talker
from camera_audio_bridge.camera_mcp_client import CameraMCPClient
from camera_audio_bridge.camera_speaker_provider import CameraSpeakerProvider
from camera_audio_bridge.segment_scheduler import SegmentScheduler
URL, TOK = "http://192.168.1.137:8766", "~/.mcp/mjsxj02cm"
mk = lambda: CameraSpeakerProvider(CameraMCPClient(URL, TOK), poll_interval_s=0.03)
ctl = mk(); UP, PL = mk(), mk()   # 3 long-lived connections; the camera 503s when many are leaked
T = {"chinese": "我是LLaDA-Live，您好！我是您的出行助手。今天可以帮您查询航班、订票和行程安排。",
     "english": "Hello, I am LLaDA Live, your travel assistant. Today I can help you look up flights, book tickets and plan your itinerary."}
tk = Talker(LAB / "models/LLaDA3.0-Live-GGUF", "CUDA0", 6, "Q5_0", 256); tk.prewarm()
def cam():
    s = ctl.client.call_tool("get_audio_stream_status"); st = ctl.get_status()
    return dict(mono=s["camera_mono_ms"], vol=st.volume_percent, c=st.raw["playback_counters"], clips=st.clips_count, stream=s["state"],
                pauses=s["playback_pauses"], helper_restarts=s["helper"]["restarts_in_window"], last_error=st.last_error)
def pct(v, q): v = sorted(v); return v[min(len(v) - 1, int(round(q / 100 * (len(v) - 1))))] if v else None

out = {"start": cam(), "configs": {}}
print("start", out["start"], flush=True)
AGG = [800, 400, 1600, 3200]
for agg in AGG:
    trials = []
    for i in range(10):
        lang = ["chinese", "english"][i % 2]
        s = SegmentScheduler(UP, PL, aggregation_ms=agg, max_prefetch=2); s.start()
        t0 = time.perf_counter(); n = 0
        for pcm in tk.synthesize_stream(iter([T[lang]]), language=lang):
            s.push_frame(pcm); n += 1
        gen_s = time.perf_counter() - t0
        m = s.finish(); wall = time.perf_counter() - t0
        done = [c for c in m.clips if c.outcome == "completed"]
        gaps = [c.gap_ms for c in m.clips if c.gap_ms is not None]
        tr = dict(lang=lang, frames=n, audio_s=n * .08, gen_s=round(gen_s, 2), wall_s=round(wall, 2), clips=len(m.clips), completed=len(done),
                  ttfa_proxy_ms=round(m.ttfa_proxy_ms, 1) if m.ttfa_proxy_ms else None,
                  conv_ms=[round(c.conv_ms, 2) for c in m.clips], upload_ms=[round(c.upload_ms, 1) for c in m.clips],
                  play_req_ms=[round(c.play_req_ms, 1) for c in m.clips], gaps_ms=[round(g) for g in gaps],
                  completion_overhead_ms=[round(c.completion_overhead_ms) for c in m.clips], max_depth=m.max_queue_depth,
                  max_outstanding=m.max_outstanding, upload_failures=m.upload_failures, play_failures=m.play_failures, dropped=m.dropped_clips,
                  helper_cpu_ms=[c.helper_cpu_ms for c in m.clips], helper_rss_kb=[c.helper_rss_kb for c in m.clips],
                  outcomes=[c.outcome for c in m.clips])
        trials.append(tr)
        print(agg, i, {k: tr[k] for k in ("lang", "audio_s", "wall_s", "clips", "completed", "ttfa_proxy_ms", "max_depth", "dropped")},
              "gap p50", S.median(gaps) if gaps else None, flush=True)
        time.sleep(1.0)
    out["configs"][agg] = trials
    out["cam_after_%d" % agg] = cam()
    json.dump(out, open(LAB / "results/a63b_bench.json", "w"), indent=1, default=str)

out["end"] = cam(); print("end", out["end"])
json.dump(out, open(LAB / "results/a63b_bench.json", "w"), indent=1, default=str)
