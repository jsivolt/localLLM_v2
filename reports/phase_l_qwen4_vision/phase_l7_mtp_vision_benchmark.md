# Phase L7 — MTP & Vision Compatibility

Config: 3 × RTX 3060, layer split auto, `-fitt 64`, mmproj-F16 on CUDA0, 32K ctx, f16 KV, `-ub 2048`, `--cache-ram 2048`, temperature 0, thinking off. MTP via `--spec-type draft-mtp --spec-draft-n-max N` (the flags the production profiles already use). Harness `tools/l_l7.py`; rows in `benchmark_results.csv` (phase `L7`, configs `3gpu_32k_f16_mtp{0..4}` and `3gpu_128k_f16_mtp2`).

## 1. Compatibility verdict

**MTP and vision input work together in this build.** For every N = 1…4 the server started with both `--mmproj` and the MTP draft context (log: `creating MTP draft context against the target model`), `/props` reports `modalities {vision: true, video: true}`, and 21/21 requests succeeded per N (single image, multi-image, image+text, 3-turn image conversation with prompt cache). Draft tokens are generated and accepted on image-conditioned requests (`timings.draft_n`, `timings.draft_n_accepted`). No fallback to MTP-off is needed. (MTP + native video input was not tested: NOT TESTED.)

Correctness: mean accuracy score is **0.976 for every N including MTP-off** (the only sub-1.0 task is `single_describe` = 0.83, the same keyword-check miss as in L3/L5, identical for every N). With greedy sampling the MTP outputs scored the same as MTP-off; text was not byte-identical in every case (e.g. `multiturn_t3` ran to 47–160 tokens depending on N because the continuation diverged in wording), so do not rely on bit-identical output.

## 2. Results (32K, 3 reps where n=3; tg = generation tok/s from `timings`; acceptance = accepted/drafted over all reps)

| Workload | MTP | TTFT s | E2E s | TG tok/s | TG vs off | Draft acc. |
|---|---|---:|---:|---:|---:|---:|
| single_describe (1080p, 250 tok) n=3 | off | 2.11 | 5.92 | 65.5 | — | — |
| | N=1 | 2.20 | 5.28 | 80.9 | +23 % | 82 % |
| | N=2 | 2.21 | 5.19 | 83.6 | +28 % | 67 % |
| | N=3 | 2.21 | 5.46 | 76.7 | +17 % | 52 % |
| | N=4 | 2.23 | 5.70 | 71.8 | +10 % | 44 % |
| single_ui_screenshot (63 tok) n=1 | off | 2.19 | 3.22 | 60.0 | — | — |
| | N=1 / 2 / 3 / 4 | 2.33 / 2.35 / 2.34 / 2.36 | 3.15 / 3.09 / 3.05 / 3.08 | 75.7 / 83.6 / 87.8 / 85.8 | +26 / +39 / +46 / +43 % | 94 / 85 / 81 / 72 % |
| single_counting (27–34 tok) n=1 | off | 2.27 | 2.74 | 49.0 | — | — |
| | N=1 / 2 / 3 / 4 | 2.36 / 2.38 / 2.37 / 2.40 | 2.86 / 2.87 / 2.86 / 2.91 | 58.1 / 58.7 / 57.6 / 55.3 | +19 / +20 / +18 / +13 % | 79 / 71 / 51 / 50 % |
| multi_diff (2 images, ≈110 tok) n=3 | off | 1.66 | 3.35 | 66.3 | — | — |
| | N=1 | 1.85 | 3.10 | 86.1 | +30 % | 93 % |
| | N=2 | 1.86 | 3.05 | 99.4 | +50 % | 88 % |
| | N=3 | 1.85 | 2.96 | 100.9 | +52 % | 80 % |
| | N=4 | 1.86 | 2.95 | 100.3 | +51 % | 73 % |
| multi_locate (3 images, 24 tok) n=1 | off | 2.43 | 2.91 | 48.2 | — | — |
| | N=1 / 2 / 3 / 4 | 2.74 / 2.75 / 2.76 / 2.76 | 3.19 / 3.24 / 3.22 / 3.24 | 51.6 / 47.9 / 49.7 / 48.1 | +7 / −1 / +3 / 0 % | 64 / 55 / 43 / 39 % |
| mixed_text_image (≈66 tok) n=3 | off | 2.48 | 3.53 | 61.8 | — | — |
| | N=1 | 3.24 | 4.05 | 80.4 | +30 % | 91 % |
| | N=2 | 3.25 | 4.00 | 87.1 | +41 % | 85 % |
| | N=3 | 3.25 | 3.90 | 99.7 | +61 % | 89 % |
| | N=4 | 3.25 | 3.92 | 97.4 | +58 % | 77 % |
| multi-turn, turn 1 (image + question; cache cold for turn) n=3 | off / 1 / 2 / 3 / 4 | 0.43 / 0.49 / 0.49 / 0.48 / 0.49 | 1.07 / 0.98 / 0.91 / 0.79 / 0.84 | 66.4 / 85.4 / 99.7 / 98.6 / 85.9 | — / +29 / +50 / +48 / +29 % | — / 91 / 90 / 81 / 58 % |
| multi-turn, turn 2 (cached) n=3 | off / 1 / 2 / 3 / 4 | 0.25 / 0.31 / 0.31 / 0.31 / 0.31 | 1.77 / 1.57 / 1.46 / 1.31 / 1.06 | 65.7 / 82.2 / 91.8 / 90.8 / 97.1 | — / +25 / +40 / +38 / +48 % | — / 86 / 79 / 68 / 71 % |
| multi-turn, turn 3 (cached) n=3 | off / 1 / 2 / 3 / 4 | 0.27 / 0.31 / 0.32 / 0.32 / 0.32 | 1.79 / 0.96 / 0.82 / 1.12 / 2.01 | 66.1 / 82.6 / 91.2 / 85.1 / 94.4 | — / +25 / +38 / +29 / +43 % | — / 86 / 78 / 61 / 66 % |

(E2E in the multi-turn and N=4 turn-3 rows is not comparable between N because the generated length differs: 47–160 tokens. Use TG there. Std-dev of TG over the 3 reps is ≤ 0.5 tok/s except `single_describe` N=4 (±1.6); single-rep rows (n=1) have no variance estimate and should be read as indicative.)

Overall acceptance across all 21 requests: **N=1 86 %, N=2 76 %, N=3 64 %, N=4 58 %**.

## 3. Cost of MTP with vision

| | MTP off | MTP on (any N) |
|---|---|---|
| Model weights on GPU | 21 658 MiB | 22 224 MiB (+566 MiB) |
| Idle VRAM (CUDA0 / 1 / 2) | 9847 / 8018 / 8715 | 9845 / 8014 / **10 349** (N=1) … 9847 / 8016 / 10 351 (N=4) |
| Peak VRAM during requests | 10 009 / 8072 / 8771 | 10 017 / 8078 / **10 461** |
| Extra VRAM | — | **≈ +1.7 GiB, all on CUDA2** (the GPU holding the MTP layer); independent of N |

The mmproj stays on CUDA0, so the vision overhead (+1.1 GiB on CUDA0) and the MTP overhead (+1.7 GiB on CUDA2) land on different GPUs; neither card exceeded 10.5 GiB.

**Prefill (TTFT) gets slower with MTP:** +0.09 s for one 1080p image (2.11 → 2.20 s, +4 %), +0.19 s for two images, +0.31 s for three images, and **+0.77 s (+31 %) for the image+long-text request** (the MTP draft context also processes the prompt). This is independent of N.

## 4. Break-even

Using the measured TTFT penalty and N=2 TG gain, MTP-2 pays for itself in end-to-end time only when the answer is long enough: ≈ ΔTTFT / (1/TG_off − 1/TG_mtp).
- one 1080p image: 0.10 s / (1/65.5 − 1/83.6 = 3.3 ms) ≈ **30 output tokens**
- image + long text: 0.77 s / (1/61.8 − 1/87.1 = 4.7 ms) ≈ **165 output tokens**
Consistent with the measurements: ≤ 66-token answers on the mixed request were **13 % slower end to end** with MTP-2 (3.53 → 4.00 s); 27–34-token counting answers were 5 % slower; 24-token 3-image locate 11 % slower; the 250-token description was 12 % faster (5.92 → 5.19 s) and a 113-token two-image diff 9 % faster (3.35 → 3.05 s). With prompt cache (turns 2–3) there is no prefill penalty to speak of and MTP is a clear win (turn 2 E2E 1.77 → 1.46 s with N=2, same-length answers). The break-even is a derived estimate, not a separate measurement.

## 5. 128K with MTP and vision (one configuration, 2 reps)

3 GPU, 128K, f16 KV, MTP-2, mmproj on CUDA0, **`-ub 512`** (the Phase J `agent_3gpu` batch setting), `-fitt 64`: started in 7 s, idle VRAM 10 145 / 8460 / 10 237 MiB, peak **10 287 / 8492 / 10 291 MiB** (≈ 2.0 GiB free on every GPU), 100 % request success, scores identical to the 32K runs, TG 82–97 tok/s (single_describe 83.9, multi_diff 92.5, mixed 86.2, multi-turn 87–97), draft acceptance 55–87 %, 1080p TTFT 2.06 s. **128K + MTP-2 + vision fits on 3 × 12 GB with ≈ 2 GiB of headroom**, more than the 128K f16 `-ub 2048` MTP-off configuration of L6 (peak 11 221 MiB on CUDA0) because `-ub 512` keeps the compute buffers small. (Not a controlled comparison: different ctx, so the TTFT improvement vs. the 32K `-ub 2048` rows is confounded.) A long-text fill at 128K with MTP + vision was not run: NOT TESTED.

## 6. Recommendation

- **Keep MTP.** It is compatible with vision, accuracy is unchanged, and for answers longer than ≈ 30–165 tokens, or whenever the prompt cache is warm, it increases end-to-end speed.
- **N = 2 for a vision-capable agent/production profile.** N=2 has the best or near-best TG in every workload that gains at all, 76 % acceptance (N=3: 64 %, N=4: 58 %), and matches the Phase J agent profile (MTP-2). N=3 is only ahead on structured/short outputs (UI screenshot +46 % vs +39 %, mixed +61 % vs +41 %, multi_diff 101 vs 99 tok/s) and behind on free-form description (76.7 vs 83.6 tok/s) — a mean of ≈ +35 % vs +34 % across the nine workload rows, i.e. no real difference; N=4 is not better than N=3 overall (mean ≈ +33 %, acceptance 58 %). N=1 is the most conservative (86 % acceptance, +23…30 %).
- **For one-shot short-answer image queries (counting, classification, locate, JSON with < 50 tokens, camera snapshots) use MTP OFF** — it is up to 13 % faster end to end because MTP adds 0.1–0.8 s to prefill. The Camera/Printer snapshots in L9/L10 are such requests (JSON ≈ 60–150 tokens, borderline).
- Fallback if VRAM on CUDA2 is needed: MTP-off (frees ≈ 1.7 GiB on CUDA2).

## 7. Limits
- Single-rep rows for UI, counting, locate (n=1) – indicative. 3 reps elsewhere.
- Acceptance numbers are over very short generations (24–250 tokens) with images, not long coding outputs.
- NOT TESTED: MTP + video input; MTP + 128K long-text fill; MTP with `--image-max-tokens` changes.
- Operational note: the first N=4 run aborted client-side with a JSON decode error in the SSE stream (the server was healthy and was stopped by the harness). The client previously used `iter_lines(decode_unicode=True)`; it now splits on bytes (`vision_api_client.py`), and N=4 was re-run in full (its earlier partial rows were removed from the CSV before re-running; this report uses the complete re-run). The root cause of the truncated line was not proven.
- `results/phase_l/l7_results.json` holds the per-N idle-VRAM records; entry `"2"` was overwritten by the 128K run (the 32K N=2 record is in the CSV).
