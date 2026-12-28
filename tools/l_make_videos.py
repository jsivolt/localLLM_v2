#!/usr/bin/env python3
"""Phase L4: synthetic test videos with known event times. 1280x720, 10 fps, H.264 (static-ffmpeg).
Events (T = duration): red ball moves left->right over the whole clip; background switches light->dark at T/2; blue square appears at 0.75*T.
A 't=SSS.Ss' clock is burned into every frame (lets us check timestamp reading vs. sampled-frame time)."""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l_make_testset as ts
import static_ffmpeg; static_ffmpeg.add_paths()
OUT = os.path.join(ts.ROOT, "data", "phase_l", "videos"); os.makedirs(OUT, exist_ok=True)
FPS = 10
for T in (5, 10, 30, 60):
    p = os.path.join(OUT, f"event_{T}s.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", p]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(T * FPS):
        c = ts.C(1280); ts.video_frame_scene(c, i / FPS, T); pr.stdin.write(c.im.tobytes())
    pr.stdin.close(); pr.wait(); print(p, os.path.getsize(p) // 1024, "KiB")
