# Phase J4 — Multi-GPU Inference Architecture

Data: `results/phase_j/gpu_scaling.csv` (phase `J4`, plus J2 rows for reference), logs `logs/server_J4_*.log`, driver `tools/phase_j4.py`. Same model/commit/corpus/needle protocol as J2 (Q4_0 KV, `-t 6 -b 2048 -ub 1024`, MTP off, `-c` = tested ctx, 3 reps with needle depth rotating 10/50/90 %). All rows below are correctness-gated (`valid=1`).

## 1. Results (mean of 3 reps)

| Architecture | Ctx | PP tok/s | TG-long | TG-short | TTFT s | GPU W (needle avg) | VRAM MiB (peak, per GPU) |
|---|---|---:|---:|---:|---:|---:|---|
| **J4-A layer, auto** (J2) | 32K | 3406 | 61.1 | 66.0 | 8.7 | 322 | 8245 / 7406 / 8157 |
| J4-A layer, auto (J2) | 128K | 3389 | 56.2 | 66.1 | 34.9 | 364 | 8955 / 8182 / 8867 |
| J4-A layer, `-ts 1,1,1` (J2) | 32K / 128K | 3390 / 3385 | 61.4 / 56.3 | 66.3 | 8.7 / 34.8 | 322 / 362 | |
| J4-C layer, `-ts 4,4,3` (J2) | 32K / 128K | 3423 / 3413 | 61.2 / 56.3 | 66.4 | 8.7 / 34.6 | 324 / 364 | 8781/8414/6613 · 9557/9124/7323 |
| J4-C layer, `-ts 3,3,2` | 32K / 128K | 3266 / 3245 | 61.4 / 56.1 | 66.3 / 66.1 | 9.1 / 36.5 | 315 / 354 | 6083 on x8 card (32K) |
| J4-C layer, `-ts 5,5,3` | 32K / 128K | 3181 / 3157 | 61.3 / 56.2 | 66.3 | 9.3 / 37.5 | 316 / 348 | |
| J4-C layer, `-ts 2,2,1` | 32K / 128K | 3082 / 2997 | 61.3 / 56.3 | 66.4 / 66.2 | 9.6 / 39.5 | 309 / 338 | 4857 on x8 card (32K) |
| J4-C device order x8-card first (`2,0,1`) | 32K / 128K | 3422 / 3436 | 61.5 / 56.3 | 66.7 / 66.5 | 8.7 / 34.5 | 324 / 365 | |
| J4-C device order x8-card middle (`0,2,1`) | 32K / 128K | 3432 / 3440 | 61.4 / 56.4 | 66.4 / 66.7 | 8.7 / 34.4 | 329 / 364 | |
| **J4-B tensor split (`-sm tensor`)** | 32K | **904** | 45.2 | 51.8 | 32.8 | 227 | 8246 / 8555 / 8474 |
| J4-B tensor split | 128K | **870** | 43.9 | 51.9 | 135.9 | 239 | 8893 / 9233 / 9149 |

(3 GPU auto = J2 numbers, not re-run; the J4 order rows are the same configuration with a permuted physical GPU order.)

## 2. J4-B Tensor split

- **Supported**: `-sm tensor` loads and generates correct output on 3 GPUs in this build (uses the "meta" backend; every needle/arithmetic gate passed). The allocation parser cannot split per-device model bytes for the Meta device; VRAM above is from nvidia-smi.
- **Result: much slower** — PP −73 % at 32K (904 vs 3406) and −74 % at 128K; TG −26 % (long, 32K) / −22 % (128K) / −21 % (short). Power also lower (227–239 W) → the GPUs are waiting, not computing.
- **Why (from the logs and J1)**:
  - There is **no P2P** (all pairs NODE) so every all-reduce is staged through host memory (J1 measured ≈3.8–4.3 GB/s host-staged peer copies; H2D 8.1–8.8 GB/s on x16 and 6.3–6.7 GB/s on the x8 card).
  - **NCCL is not compiled in**: `NCCL not compiled in; falling back to internal AllReduce`. Then `internal AllReduce init failed (n_devices != 2?); falling back to meta-backend butterfly` — the fast internal AllReduce only supports 2 devices, so the 3-GPU run uses the slow butterfly path.
  - Tensor split issues all-reduces per layer, i.e. synchronisation per layer instead of one boundary transfer per GPU in layer split; on a PCIe-staged topology that dominates.
- **2-GPU tensor split (g0+g1, 32K)**: does **not start** — CUDA out-of-memory at load (`llama_params_fit is not implemented for SPLIT_MODE_TENSOR`, so no automatic fitting and a 21.5 GiB model plus buffers does not fit 2 × 12 GiB). Result: **INVALID / NOT RUNNABLE** (row recorded as `startup FAILED`/invalid rows; not a performance number).
- **`-sm row`**: fails at load (`device CUDA0 does not support split buffers`) → not supported in this build.
- **NCCL**: not available; per instructions the production engine was not rebuilt/upgraded. Even with NCCL, the missing P2P (host-staged) would limit gains. Recompiling with NCCL is NOT TESTED.

## 3. J4-C Asymmetric allocation

- Auto allocation (layer count per GPU ≈ 42/3 weighted by free VRAM) is already the best or tied-best. Giving the x8 card *less* work **reduces** PP: `-ts 3,3,2` −4 %, `-ts 5,5,3` −7 %, `-ts 2,2,1` −10 % vs auto at 32K; TG is unchanged (all within ±0.3 %). `-ts 4,4,3` (≈ auto's layer counts) is +0.5 % (noise).
- Physical device order (x8 card first, middle, last) is irrelevant (≤ 0.4 %, 3422–3440 vs 3406/3389 at 32K/128K).
- Hence the x8 link of GPU2 is **not** a bottleneck for layer split — only small activation tensors cross the link at layer boundaries; shifting layers off GPU2 just makes the other two cards do more serial work.
- No benefit from starving the low-bandwidth GPU: **assumption "give less work to the x8 GPU" is refuted by measurement.**

## 4. Decision (J4)

**Best 3-GPU architecture: `--split-mode layer`, `-ngl auto -fitt 64`, default (auto) distribution.** Balanced `-ts 1,1,1` and `-ts 4,4,3` are equivalent (±0.7 %) and need no manual tuning; use auto so that MTP/KV changes are fitted automatically. Tensor split and row split are rejected (slower / unsupported / OOM at 2 GPUs). No new engine build needed.

## 5. NOT TESTED

`-sm tensor` with NCCL; tensor split at 64K/16K; tensor split with MTP; GPU pair combinations with tensor split other than g0+g1 (OOM); `-ts` with MTP.
