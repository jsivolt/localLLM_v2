# Summary — Phase A: LLaDA3.0-Live local deployment

## Verdict: **PARTIAL PASS**

All quantitative acceptance criteria are met on one RTX 3060. The only gap is that no human microphone / browser / audible-quality check was possible on this headless host (protocol-level testing with synthetic TTS speech was used instead). Expect PASS after a ~10-minute manual browser check.

| Acceptance criterion | Result |
|---|---|
| Model loads, no OOM | ✅ 8.95 GiB peak (single GPU, original encoder + Q5_0 Talker); 9.8 GiB with 128k context |
| zh / en speech in and out | ✅ coherent replies in both languages, valid audio (⚠ not listened to) |
| Self-check: 5 timed cycles < 400 ms | ✅ max 157 ms (all three configs ≤ 160 ms) |
| Audio RTF < 1 | ✅ 0.20–0.24 |
| Interruption success ≥ 90 % (≥ 20 trials) | ✅ 81/81 (41 voice barge-in + 40 manual) |
| 30 min continuous, no crash | ✅ 1814 s, 4534 chunks, 0 errors, 0 deadline misses (max 113 ms) |
| Existing Qwen4 / AI Camera unaffected | ✅ none running during the work; nothing of `~/localLLM_v2`, global CUDA, or driver was changed; other GPUs untouched except the dual-GPU test on GPU 1 |

## Recommendation

* **Quantization:** Thinker Q4_K_M + original audio encoder + Talker Q5_0 (the official default; fits with 2.5 GiB spare). The compact set (Q8_0 encoder + Q4_0_MTP Talker, −1.2 GiB, 16 % faster Talker) is a valid fallback but marked experimental and showed slower voice-barge-in decisions in a small sample.
* **GPU allocation:** one dedicated RTX 3060 (GPU 0), `--context 131072`, loopback port 18884. Dual-GPU component split works (`--device CUDA0 --audio-device CUDA1`; 5.9 + 4.2 GiB) but gives no speed-up; use it only if GPU 0 must be shared. Three-GPU use is not supported by the runtime (single llama.cpp device, no split) and not needed.
* **Bottlenecks:** none computational (≈ 150 ms of the 400 ms budget; GPU util mean ~20 %). Latency is protocol-bound (400 ms chunk → TTFA ≈ 0.5–0.6 s, voice barge-in detection up to one chunk). The practical limit is **context length**: default 8192 ends a call after ~2.7 min; 131072 allows ~45 min.

## Next phase suggestions

1. Manual browser test with a real mic/speakers (echo, noise, backchannels, voice quality), including the English offline `--output` language-tag issue.
2. Add auto-reconnect / session rotation at ~40 min, or evaluate context management.
3. Co-location test with Qwen4 and AI Camera on the other GPUs (the lab uses 9.8 GiB of GPU 0 only) and measure interference under load.
4. Decide on the delegation path (preview → real agent) with explicit sandboxing; currently disabled by design.
5. Run a longer soak (2 h) and a 20+ voice-sample test with real human speech/accents.

## Files

`environment_report.md`, `deployment_report.md`, `offline_validation.md`, `realtime_validation.md`, `performance_report.md`, `deployment_manual.md`, `summary.md` in `llada-live-lab/` of the repo (raw data in `results/`). The demo server is stopped; GPUs are idle (15/88/15 MiB).
