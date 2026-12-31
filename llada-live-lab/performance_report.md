# Performance Report (Phase A5)

Each config: official self-check, Talker-only RTF (`scripts/rtf_bench.py`, warm), and an 18-scenario real-time WebSocket run (6 QA, 6 voice barge-in, 6 manual interrupt; zh/en alternating; ~5 min) with 1 Hz GPU sampling. Single-GPU recommended also has the 30-min soak (`realtime_validation.md`). Thinker is always Q4_K_M. All with `--context 131072`.

| Metric | **Single GPU – recommended** (enc orig / Talker Q5_0) | **Single GPU – compact** (enc Q8_0 / Talker Q4_0_MTP) | **Dual GPU – component split** (Thinker GPU0; enc+Talker GPU1; recommended quants) |
|---|---:|---:|---:|
| VRAM peak GPU0 | 9821 MiB | 8601 MiB | 5871 MiB |
| VRAM peak GPU1 | – | – | 4162 MiB |
| GPU util mean / p95 / max (GPU0) | 18 / 51 / 92 % | 18 / 54 / 89 % | 7 / 28 / 53 % |
| GPU util mean / p95 / max (GPU1) | – | – | 12 / 40 / 95 % |
| Self-check combined p50 / max (budget 400) | 152.8 / 157.5 ms | 139.3 / 143.6 ms | 155.4 / 160.0 ms |
| Self-check cycles over budget | 0/5 | 0/5 | 0/5 |
| Audio RTF (Talker, zh / en) | 0.232 / 0.237 | 0.195 / 0.201 | 0.235 / 0.241 |
| Talker packet (80 ms audio) p50 / p95 | 17.2 / 17.4 ms | 14.6 / 14.9 ms | 17.5 / 17.5 ms |
| Talker first packet | 136 ms | 109 ms | 137 ms |
| Chunk latency p50 / P95 / P99 / max | 45.1 / 69.6 / 73.0 / 81.8 ms | 45.2 / 71.0 / 77.1 / 82.5 ms | 44.6 / 70.1 / 72.6 / 84.5 ms |
| 400 ms deadline miss rate | 0 / 765 (0 %) | 0 / 810 (0 %) | 0 / 765 (0 %) |
| Time to first audio p50 / p95 | 554 / 614 ms | 538 / 590 ms | 554 / 616 ms |
| Manual interrupt latency | 0.7 ms | 0.8 ms | 0.7 ms |
| Voice barge-in → cancel p50 / max | 49 / 53 ms | 451 / 850 ms | 53 / 59 ms |
| Resumption latency p50 / p95 | ≈ 495 / 497 ms | ≈ 493 / 495 ms | ≈ 494 / 505 ms |
| Interruptions succeeded / resumed | 12/12, 12/12 | 12/12, 12/12 | 12/12, 12/12 |
| 30-min soak | **pass**, miss 0/4534, p95 88 ms | not run | not run |
| CPU / RAM (server) | 30-min soak: ≈ 114 % CPU (≈ 1 core), RSS 1.3 GB, system RAM ≤ 4.4 GiB. Per-config CPU sampling in the 5-min runs failed (process-name match), so those columns are omitted; system RAM used peaked at 4.1–4.3 GiB in all runs. |

Per-chunk latency by state (recommended, soak): listen p50 53 ms, silence 56 ms, response 81 ms (p95 98 ms).

## Interpretation

* **Bottleneck:** not compute. Thinker step ≈ 66 ms and five-packet Talker ≈ 87 ms leave > 240 ms of the 400 ms budget unused. Perceived latency is dominated by the protocol: the model answers on the next 400 ms chunk (TTFA ≈ 0.5 s from the last speech frame) plus mic capture/browser playback. Voice barge-in detection granularity is also one chunk (up to ~0.45–0.85 s when decided one chunk late; the compact quant showed more late decisions — small sample, n = 6, treat as noise/possible quality effect).
* Audio RTF ≈ 0.2–0.24 (≪ 1) in all configs. Compact quant is ~16 % faster and saves 1.2 GiB VRAM but is labelled experimental.
* Dual-GPU component split gives **no latency gain** (cross-device PCIe `NODE` hops add ~3 ms) but frees ~4 GiB on GPU0 (5.9 GiB used) — useful only if GPU0 must co-host another service.
* The default context (8192) is the practical limit for call length, not VRAM.

## Three-GPU configuration — not tested (by design)

The runtime selects one llama.cpp device (`--device`) and one speech device (`--audio-device`, encoder and Talker together); `live.cpp` has no tensor-split / layer-split option. A third GPU cannot be used without modifying the runtime, and there is no need (single GPU peak 9.8 GiB of 12). Multi-GPU memory was not treated as pooled.

Artifacts: `results/bench/*`, `results/soak_analysis.json`.
