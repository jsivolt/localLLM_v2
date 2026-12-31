"""Talker-only audio real-time factor: usage rtf_bench.py MODEL_ROOT DEVICE TALKER_PROFILE OUT.json"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/sihot/localLLM_v2/llada-live-lab/repo/gguf"); sys.path.insert(0, "/home/sihot/localLLM_v2/llada-live-lab/repo/hf")
from speech import Talker
root, dev, prof, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
t = Talker(root, dev, 6, prof, 256); t.prewarm()
texts = [("chinese", "你好，我是你的语音助手。今天天气很好，适合出门散步，也适合在家读一本好书。"),
         ("english", "Hello, I am your voice assistant. The weather is nice today, which is great for a walk or a good book.")]
res = {}
for rep in range(2):  # first rep is warm-up
    for lang, text in texts:
        gaps, n0 = [], 0
        t0 = time.perf_counter(); last = t0; first = None
        for pcm in t.synthesize_stream(iter([text]), language=lang):
            now = time.perf_counter(); gaps.append(now - last); last = now
            first = first or now - t0; n0 += pcm.size
        total = time.perf_counter() - t0; audio = n0 / 24000
        if rep:
            g = np.array(gaps) * 1000
            res[lang] = dict(audio_s=round(audio, 2), wall_s=round(total, 3), rtf=round(total / audio, 3), first_packet_ms=round(first * 1000, 1),
                             packet_ms_p50=round(float(np.percentile(g, 50)), 1), packet_ms_p95=round(float(np.percentile(g, 95)), 1), packet_ms_max=round(float(g.max()), 1))
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res))
