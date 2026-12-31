# Offline Validation (Phase A3)

Single RTX 3060 (`CUDA_VISIBLE_DEVICES=0`), **recommended config: Thinker Q4_K_M / Encoder original / Talker Q5_0**, default context 8192, `HF_HUB_OFFLINE=1`. **No OOM, so the compact fallback was not needed for this phase** (it was benchmarked separately in `performance_report.md`; no silent downgrade occurred).

| Test | Result |
|---|---|
| Model loading | OK. `offloaded 25/25 layers to GPU` (Thinker 4728 MiB on GPU, KV 864 MiB at 128k ctx); placement plan: budget 11785 MiB, reserve 1344 MiB. Start-to-ready ≈ 1 min (warm page cache). |
| Unit checks | `test_ggml.py` 9/9, `test_startup.py` 6/6 OK |
| Official self-check (`run.py --self-check`) | `status: within_budget`, 5/5 timed cycles ≤ 400 ms. Warm-up 381 ms (reported separately); Thinker p50 66.2 ms; five 80 ms packets p50 86.6 ms; **combined p50 152.7 ms, max 157.3 ms**; encoder and Talker on CUDA0. Exit code 0. |
| Chinese WAV in | `zh_q1.wav`, `zh_q2.wav` → coherent Chinese reply (e.g. “我是LLaDA-Live，您好！我是您的出行助手。今天可以帮您查询航班、订票和行程安排。”) |
| English WAV in | `en_q1.wav`, `en_q2.wav` → coherent English reply (e.g. “Sure. The Moon is moving away from Earth by about 3.8 centimeters each year. …”) |
| Speech reply generation (`--output reply.wav`) | 24 kHz mono 16-bit WAV: replies 5.4–14.7 s, all samples finite, RMS ≈ 0.043–0.047, peak 0.24–0.36 (not silent/clipped). |
| 10 consecutive runs (zh/en alternating, fresh process each) | **10/10 exit 0**, 27.9–30.0 s wall each (includes model load, 400 ms-chunk replay + 24 tail chunks, synthesis). Replies are bit-identical for identical input (greedy/seeded). |
| VRAM peak (GPU0, 200 ms sampling, all 10 runs) | **8953 MiB** of 12288 (≈ 3.3 GiB headroom); idle before load 15 MiB. Self-check alone: 8951 MiB. |

Caveats
* Test input is synthetic TTS speech (Piper), not a human voice.
* `run.py --output` hardcodes `language="chinese"` for the Talker, so English replies written through that offline path are rendered with the Chinese language tag. The web path (used in `realtime_validation.md`) detects language per reply. Audio quality was checked numerically only (nobody listened; the host has no audio device).

Artifacts: `results/offline_rec/` (reply WAVs, logs, `summary.json`), `selfcheck_rec.log`, `results/events_*.jsonl`.
