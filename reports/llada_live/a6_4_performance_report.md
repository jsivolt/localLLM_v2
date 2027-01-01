# A6.4 — Performance Report

Host AI-06, GPU 0 (RTX 3060 12 GB), LLaDA Q4_K_M / Audio original / Talker Q5_0, context 131072. Camera MJSXJ02CM Phase 8C-7B, volume 30 % (unchanged).

## Microphone path

| Metric | Value |
|---|---|
| Audio received | 44 999 frames / 30 min, 0 lost, 0 invalid |
| Camera stream data rate | ≈ 8.6 KB/s + 24 B/frame headers (≈ 290 KB/min) |
| Listening coverage | 99.4 % (60 s), 99.8 % (5 min), 99.97 % (30 min; remainder = start-up) |
| LLaDA chunk latency (per 400 ms frame) | P50 42–52 ms, P95 45–61 ms, max 113 ms (400 ms budget) |
| Sender cadence error | P95 ≈ 2 ms, max ≈ 3 ms |
| Mic first block after `start` | 0.56–1.05 s |
| HTTP disconnect recovery to first block | 0.67–1.46 s |

## Reply path (closed loop, 1600 ms aggregation)

| Metric | Value |
|---|---|
| Injection end → `speech_started` | 0.47–0.87 s |
| Injection → first `play_audio` accepted | 1.55–2.64 s (median ≈ 1.8 s) |
| Clips per reply | 3–5, 0 failures over 27 |
| Camera playback overhead | ≈ 250 ms per clip (A6.3) |

Injection → first audible sound is not measured (no external recorder); `play_audio` acceptance is **not** audible time.

## Pause / resume

| Metric | Single (50) | 30-min (27) |
|---|---|---|
| First valid frame after camera-confirmed completion, P50 / P95 / max | 932 / 1125 / 1158 ms | 1002 / 1135 / 1175 ms |
| Camera-reported `resume_latency_ms` P50 / P95 | 950 / 1132 ms | — |
| From nominal clip end, P50 / P95 | 1226 / 1421 ms | — |
| Stop → playback idle, P50 / max (10) | 38 / 114 ms | — |

Camera resources: stream helper RSS ≈ 1.7–1.9 MB, CPU ≈ 0.2 s per ≈ 24 s of streaming; `restarts_in_window` 0. Whole-camera CPU/RAM is not exposed through MCP and was **not measured**.

Host: LLaDA GPU 0 only (other GPUs idle/unchanged); bridge Python process ≈ 100 MB RSS.

## Bottlenecks

1. Camera mic re-attach after playback (≈ 0.9–1.15 s) dominates resume latency; host cost < 1 ms.
2. Fixed ≈ 250 ms playback overhead per clip → use ≥ 1600 ms aggregation; back-to-back clips avoid extra mic resumes.
3. Model reply onset ≈ 1.5–2.6 s from the end of the user's prompt to the first camera playback request.
