#!/usr/bin/env python3
"""Phase L4: video understanding. Native video_url input (llama.cpp + ffmpeg) vs. client-side frame sampling (PyAV, multi-image).
Videos: data/phase_l/videos/event_{5,10,30,60}s.mp4 (events at T/2 and 0.75*T, see tools/l_make_videos.py)."""
import base64, os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l_lib import VServer, log_row, ROOT
import l_tasks
from l_tasks import J, has, frac, obj, STR
from vision_api_client import VisionClient, extract_frames

FF = "/home/sihot/.local/lib/python3.10/site-packages/static_ffmpeg/bin/linux"
VID = f"{ROOT}/data/phase_l/videos"
LENS = [int(x) for x in os.environ.get("L4_LENS", "5,10,30,60").split(",")]
FPSS = [float(x) for x in os.environ.get("L4_FPS", "0.5,1,2").split(",")]
REPS = int(os.environ.get("L4_REPS", "3"))
SCHEMA = obj(ball_direction={"type": "string", "enum": ["right", "left", "none"]},
             background_dark_time_s={"type": "number"}, blue_square_time_s={"type": "number"},
             first_event={"type": "string", "enum": ["background_change", "blue_square"]})
Q = ("In this video a red ball moves, the background colour changes from light to dark at some moment, and a blue square appears at some moment. "
     "Report the ball's horizontal direction of motion (\"right\" if it travels toward the right edge of the frame over time, \"left\" if toward the left edge), the time in seconds when the background became dark, the time in seconds when the blue square "
     "first appeared, and which of the two events happened first.")
QS = "Summarize what happens in this video."


def score_json(t, T, fps):
    j = J(t)
    tol = 1.0 / fps + 1.0
    try:
        return frac([j and j.get("ball_direction") == "right", j and abs(float(j.get("background_dark_time_s")) - T / 2) <= tol,
                     j and abs(float(j.get("blue_square_time_s")) - 0.75 * T) <= tol, j and j.get("first_event") == "background_change"])
    except Exception:
        return 0.0


def score_sum(t):
    return frac([has(t, "ball"), has(t, "red"), has(t, "left to right", "left-to-right", "to the right", "rightward", "right side", "toward the right", "across"),
                 has(t, "dark", "black", "navy", "purple", "blue background", "darker"), has(t, "square")])


def run_cfg(mode_fps, ctx=65536, ts_ms=None, tag=None, cfgname=None, lens=LENS):
    ts_ms = ts_ms or round(1000 / mode_fps)
    cfg = cfgname or f"3gpu_{ctx // 1024}k_vid_fps{mode_fps}"
    extra = ["--video-ffmpeg-dir", FF, "--video-fps", str(mode_fps), "--video-timestamp-interval", str(ts_ms), "--image-max-tokens", "256"]
    with VServer(tag or f"l4_fps{mode_fps}", ctx=ctx, extra=extra) as srv:
        srv.ask("hi", [l_tasks.P("landscape", 640)], max_tokens=8)
        for T in lens:
            path = f"{VID}/event_{T}s.mp4"
            b64 = base64.b64encode(open(f"{VID}/event_{T}s_360p.mp4", "rb").read()).decode()   # native path gets the 640x360 encode (same per-frame token budget as the sampled frames)
            # ---- native video
            for rep in range(1, REPS + 1):
                r, m = srv.ask(Q, videos=["data:video/mp4;base64," + b64], schema=SCHEMA, max_tokens=120)
                sc = score_json(r.text, T, mode_fps) if r.ok else 0.0
                log_row("L4", cfg, f"native:{T}s", T, rep, m, score=sc, notes=("" if r.ok else (r.error or "")[:90]) + f" ts_ms={ts_ms}")
                print(f"  native {T:>2}s fps={mode_fps} rep{rep} ok={r.ok} tok={m['prompt_tokens']} imgtok={m['image_tokens']} venc={m['vision_encode_ms'] and round(m['vision_encode_ms'])}ms "
                      f"ttft={m['ttft_s'] and round(m['ttft_s'], 1)}s e2e={round(m['e2e_s'], 1)}s score={sc:.2f} {r.text[:110] if r.ok else r.error[:100]}", flush=True)
            r, m = srv.ask(QS, videos=["data:video/mp4;base64," + b64], max_tokens=200)
            log_row("L4", cfg, f"native_summary:{T}s", T, 1, m, score=score_sum(r.text) if r.ok else 0.0, notes=("" if r.ok else (r.error or "")[:90]))
            print(f"  native-summary {T}s score={score_sum(r.text) if r.ok else 0:.2f}: {r.text[:200] if r.ok else r.error[:100]}", flush=True)
            # ---- frame sampling (client side, 640 px max side, timestamps preserved)
            t0 = time.perf_counter()
            frames = extract_frames(path, fps=mode_fps, max_side=640)
            t_ext = time.perf_counter() - t0
            msg = VisionClient.frames_message(Q + " The frames are sampled from the video in temporal order, each preceded by its timestamp.", frames, max_side=None)
            for rep in range(1, REPS + 1):
                r, m = srv.ask(None, messages=[msg], schema=SCHEMA, max_tokens=120)
                sc = score_json(r.text, T, mode_fps) if r.ok else 0.0
                m["e2e_s"] = (m["e2e_s"] or 0) + t_ext
                log_row("L4", cfg, f"frames:{T}s", T, rep, m, score=sc, notes=("" if r.ok else (r.error or "")[:90]) + f" n_frames={len(frames)} extract_s={t_ext:.2f} (e2e includes extraction)")
                print(f"  frames {T:>2}s fps={mode_fps} n={len(frames)} rep{rep} ok={r.ok} tok={m['prompt_tokens']} imgtok={m['image_tokens']} venc={m['vision_encode_ms'] and round(m['vision_encode_ms'])}ms "
                      f"ttft={m['ttft_s'] and round(m['ttft_s'], 1)}s e2e={round(m['e2e_s'], 1)}s score={sc:.2f} {r.text[:110] if r.ok else r.error[:100]}", flush=True)
            msg = VisionClient.frames_message(QS + " The frames are sampled from the video in temporal order, each preceded by its timestamp.", frames)
            r, m = srv.ask(None, messages=[msg], max_tokens=200)
            log_row("L4", cfg, f"frames_summary:{T}s", T, 1, m, score=score_sum(r.text) if r.ok else 0.0, notes=f"n_frames={len(frames)}")
            print(f"  frames-summary {T}s score={score_sum(r.text) if r.ok else 0:.2f}: {r.text[:200] if r.ok else r.error[:100]}", flush=True)


if __name__ == "__main__":
    for f in FPSS:
        print("=== fps", f, flush=True)
        run_cfg(f)
