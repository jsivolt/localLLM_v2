"""CLI: camera microphone -> LLaDA3.0-Live (-> camera speaker).

  python -m camera_audio_bridge.run_camera_voice --duration 60 --no-speaker --out results/a64/x.json
  python -m camera_audio_bridge.run_camera_voice --duration 300 --inject audio/zh_q1.wav,audio/en_q1.wav --inject-every 45

--inject feeds LABELLED synthetic test speech (SYNTHETIC-INJECTED); it is not a human microphone test.
No audio is written to disk; the JSON output holds counters only. Only a stream started by this process is stopped.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from scipy.signal import resample_poly

from .camera_mcp_client import CameraMCPClient
from .camera_microphone_provider import CameraMicrophoneProvider
from .camera_speaker_provider import CameraSpeakerProvider
from .camera_voice_session import CameraVoiceSession
from .llada_audio_client import LladaAudioClient

HERE = Path(__file__).resolve().parent
PIDFILE = HERE.parent / ".run" / "camera_voice.pid"


def load_wav16k(path: str) -> np.ndarray:
    w, r = sf.read(path, dtype="float32", always_2d=True)
    w = w.mean(1)
    g = gcd(r, 16000)
    w = resample_poly(w, 16000 // g, r // g).astype("float32")
    return w / max(1e-6, float(np.abs(w).max())) * 0.5


def percentile(xs, q):
    return float(np.percentile(xs, q)) if xs else None


def build(args):
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    cam = cfg["camera"]
    mk = lambda: CameraMCPClient(cam["base_url"], cam["token_file"], connect_timeout_s=cam["connect_timeout_s"],
                                 read_timeout_s=cam["read_timeout_s"], retries=cam["retries"])
    ctl = mk()
    mic = CameraMicrophoneProvider(ctl, read_timeout_s=args.mic_read_timeout, max_duration_s=args.max_duration)
    up = pl = None
    if not args.no_speaker:
        up, pl = CameraSpeakerProvider(mk()), CameraSpeakerProvider(mk())
    llada = LladaAudioClient(args.port)
    return CameraVoiceSession(mic, llada, uploader=up, player=pl, aggregation_ms=args.aggregation_ms,
                              hold_off_ms=args.hold_off_ms)


async def main_async(args) -> dict:
    sess = build(args)
    loop = asyncio.get_running_loop()
    for sg in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sg, sess.request_stop)
    clips = [load_wav16k(p) for p in args.inject.split(",")] if args.inject else []

    async def injector():
        i = 0
        await asyncio.sleep(args.inject_first)
        while clips and not sess._stop.is_set():
            sess.inject(clips[i % len(clips)])
            i += 1
            await asyncio.sleep(args.inject_every)

    t0 = time.monotonic()
    inj = asyncio.ensure_future(injector())
    err = None
    try:
        await sess.run(args.duration)
    except Exception as e:
        err = repr(e)
    finally:
        inj.cancel()
    ms, ls, v = sess.mic.stats(), sess.llada.stats, sess.v
    out = dict(mode="no-speaker" if args.no_speaker else "speaker", synthetic_injection=bool(clips), duration_s=round(time.monotonic() - t0, 1),
               exception=err, mic=ms, llada=dict(frames_sent=ls.frames_sent, real=ls.real_frames, synthetic_silence=ls.synthetic_frames,
                                                   injected=ls.injected_frames, chunks=ls.chunks, ws_errors=ls.errors, states=ls.states,
                                                   speeches=ls.speeches, audio_packets=ls.audio_packets, cancels=ls.cancels,
                                                   latency_ms_p50=percentile(ls.latencies_ms, 50), latency_ms_p95=percentile(ls.latencies_ms, 95),
                                                   latency_ms_max=max(ls.latencies_ms, default=None),
                                                   texts=ls.texts[:20]),
               session={k: v for k, v in vars(v).items() if k not in ("tick_late_ms", "mic_events")},
               tick_late_ms_p95=percentile(v.tick_late_ms, 95), tick_late_ms_max=max(v.tick_late_ms, default=None),
               mic_events=[e for e in v.mic_events if e[1] != "audio"][:200],
               resume_log=[{k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items() if not k.startswith("t_")} for r in sess.mic.resume_log],
               states=[(round(t, 2), a, b, r) for t, a, b, r in sess.state.history][:400], final_state=sess.state.state.value)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1, default=str))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=60)
    ap.add_argument("--port", type=int, default=18884)
    ap.add_argument("--no-speaker", action="store_true")
    ap.add_argument("--aggregation-ms", type=int, default=1600)
    ap.add_argument("--hold-off-ms", type=int, default=800)
    ap.add_argument("--mic-read-timeout", type=float, default=10.0)
    ap.add_argument("--max-duration", type=int, default=3600)
    ap.add_argument("--inject", default="")
    ap.add_argument("--inject-first", type=float, default=10)
    ap.add_argument("--inject-every", type=float, default=45)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    PIDFILE.parent.mkdir(exist_ok=True)
    PIDFILE.write_text(str(os.getpid()))
    out = asyncio.run(main_async(args))
    (PIDFILE).unlink(missing_ok=True)
    s = out["mic"]
    print(json.dumps(dict(final=out["final_state"], exc=out["exception"], cov=s["listening_coverage"], gaps=s["unexplained_gap_frames"],
                          blocks=s["blocks"], ws_errors=out["llada"]["ws_errors"], replies=out["session"]["replies"],
                          errors=out["session"]["errors"][:5])))
    return 0 if not out["exception"] and not out["llada"]["ws_errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
