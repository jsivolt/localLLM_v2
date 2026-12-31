"""Run N offline replays (alternating zh/en), sampling GPU VRAM peak and RTF.

usage: offline_runs.py OUTDIR N [extra run.py args...]
"""
import json, os, subprocess, sys, threading, time
from pathlib import Path
import soundfile as sf

LAB = Path("/home/sihot/localLLM_v2/llada-live-lab")
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
n = int(sys.argv[2]); extra = sys.argv[3:]
clips = [LAB / "audio" / f for f in ("zh_q1.wav", "en_q1.wav", "zh_q2.wav", "en_q2.wav")]
gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
peak = [0]; stop = threading.Event()


def sample():
    while not stop.is_set():
        v = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.strip()
        if v.isdigit():
            peak[0] = max(peak[0], int(v))
        time.sleep(0.2)


threading.Thread(target=sample, daemon=True).start()
rows = []
for i in range(n):
    clip = clips[i % len(clips)]
    wav = out / f"reply_{i:02d}.wav"
    wav.unlink(missing_ok=True)
    cmd = [sys.executable, str(LAB / "repo/gguf/run.py"), "--model-root", os.environ["GGUF_ROOT"],
           "--audio", str(clip), "--output", str(wav), "--tail", "24", *extra]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    (out / f"run_{i:02d}.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
    dur = sf.info(wav).duration if wav.exists() and wav.stat().st_size > 44 else 0.0
    rows.append(dict(run=i, clip=clip.name, rc=p.returncode, wall_s=round(wall, 2), reply_s=round(dur, 2),
                     peak_vram_mib=peak[0]))
    print(json.dumps(rows[-1]), flush=True)
stop.set()
(out / "summary.json").write_text(json.dumps(rows, indent=1))
