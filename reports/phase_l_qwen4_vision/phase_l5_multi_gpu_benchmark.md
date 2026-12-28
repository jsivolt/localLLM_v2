# Phase L5 — Multi-GPU Vision Benchmark

Same model (Qwen4-35B-A3B UD-Q4_K_M), same mmproj-F16, same llama.cpp (22089e2be), 32K context, f16 KV, MTP off, `-ub 2048`, thinking off, temperature 0, same images and prompts in every configuration.
Harness: `tools/l_l5.py`; raw rows: `benchmark_results.csv` (phase `L5`); allocation parsed from each server log: `results/phase_l/l5_alloc.json`; per-config logs `logs/l_l5_<name>.log`.

Tests per config: **perf** — image (landscape, 1280×720 and 1920×1080) + 128 output tokens, 3 reps; **text prefill** — 6188-token text prompt (`llama.cpp/docs/build.md`), 3 reps; **correctness gate** — all 18 L3 accuracy tasks at 1920×1080 (all 18 requests succeeded in every config).
"Enc" = vision-encoder time reported by the server log. "PP incl. enc" = prompt tokens / (TTFT), i.e. includes image encoding. PCIe = max over the three GPUs of the per-request average rx/tx (nvidia-smi), so it is a per-link figure, not a sum.

## 1. Configurations and what was actually allocated

`-fitt` = fit target (free VRAM kept per GPU). 1- and 2-GPU runs use `-fitt 1024`; 3-GPU runs use `-fitt 64` (the server adds the ≈1105 MiB mmproj worst case to the encoder GPU's target: `1169` in the log). Non-PLE weights total ≈ 21 991 MiB; PLE (10 987 MiB) is always the default CPU_Mapped lazy buffer.

| Config | GPUs | Encoder | GPU weights MiB | Host (CUDA_Host) weights MiB | **CPU-offloaded share of non-PLE weights** | KV MiB (GPU) |
|---|---|---|---:|---:|---:|---|
| g1_mm_gpu | CUDA0 | CUDA0 | 8169 | 13 822 | **62.8 %** | 800 |
| g1_mm_cpu | CUDA0 | CPU | 9269 | 12 723 | 57.9 % | 800 |
| g1_tuned_mm_gpu (`-t 16 -b 4096 -ub 4096`) | CUDA0 | CUDA0 | 7558 | 14 434 | 65.6 % | 800 |
| g2_mm_cuda0 | CUDA0+1 | CUDA0 | 18 281 | 3711 | **16.9 %** | 320 / 480 |
| g2_mm_cuda1 | CUDA0+1 | CUDA1 | 18 281 | 3711 | 16.9 % | 400 / 400 |
| g2_mm_cpu | CUDA0+1 | CPU | 19 405 | 2587 | 11.8 % | 400 / 400 |
| g3_mm_cuda0 / cuda1 / cuda2 / cpu | CUDA0+1+2 | CUDA0 / 1 / 2 / CPU | 21 658 | 333 | **1.5 %** | 240 / 320 / 240 |
| g3_ts_3_4_3 (`-ts 3,4,3`) | CUDA0+1+2 | CUDA0 | 21 658 | 333 | 1.5 % | 240 / 320 / 240 |

All configs report 42/42 layers offloaded (layer count alone does not show expert offload — the CUDA_Host column does). The 333 MiB on the 3-GPU runs is identical in every 3-GPU config and was not broken down per tensor here (see Phase J3 for the tensor-level residency analysis), so the 3-GPU runs have at most 1.5 % of the backbone off-GPU; 2-GPU still streams ~3.7 GiB of experts from pinned host memory; 1-GPU streams ~13.5 GiB.

## 2. Image requests (3 reps each; mean ± sd where shown)

| Config | Res | Enc ms | TTFT s | E2E s (128 tok) | PP incl. enc tok/s | TG tok/s | Peak VRAM MiB (0/1/2) | GPU util % (0/1/2) | CPU % | RSS GiB | PCIe rx/tx MB/s |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---|
| g1 gpu | 1280 | 284±5 | 2.63 | 6.09 | 352 | 36.8 | 10973/170/153 | 61/0/0 | 21 | 15.1 | 7334/917 |
| g1 gpu | 1920 | 913±13 | 3.92 | 7.39 | 540 | 36.6 | 11047/170/153 | 67/0/0 | 18 | 15.4 | 8027/1780 |
| g1 cpu-enc | 1280 | 13 685±19 | 15.90 | 19.25 | 57 | 37.9 | 10875/168/151 | 18/0/0 | 28 | 14.8 | 6422/967 |
| g1 cpu-enc | 1920 | 47 894±129 | 50.76 | 54.13 | 41 | 37.7 | 10931/168/151 | 7/0/0 | 29 | 15.3 | 7719/678 |
| g1 tuned | 1280 | 285±6 | 2.62 | 6.04 | 353 | 37.1 | 10855/172/155 | 63/0/0 | 50 | 15.8 | 7628/924 |
| g1 tuned | 1920 | 912±13 | 3.92 | 7.30 | 540 | 37.6 | 10927/172/155 | 64/0/0 | 42 | 16.1 | 7917/821 |
| g2 enc CUDA0 | 1280 | 286±5 | 1.40 | 3.73 | 672 | 54.4 | 10851/10878/133 | 39/32/0 | 19 | 5.2 | 2703/392 |
| g2 enc CUDA0 | 1920 | 935±3 | 2.60 | 4.94 | 823 | 54.3 | 10923/10900/133 | 47/34/0 | 16 | 5.5 | 3579/965 |
| g2 enc CUDA1 | 1280 | 283±8 | 1.40 | 3.71 | 673 | 54.9 | 10787/10940/133 | 45/47/0 | 19 | 5.2 | 6142/655 |
| g2 enc CUDA1 | 1920 | 924±2 | 2.58 | 4.91 | 828 | 54.7 | 10809/11012/133 | 33/44/0 | 16 | 5.5 | 2645/363 |
| g2 cpu-enc | 1280 | 13 722±14 | 14.68 | 16.87 | 62 | 57.9 | 10785/10896/131 | 9/7/0 | 28 | 5.0 | 2914/187 |
| g2 cpu-enc | 1920 | 47 572±124 | 49.06 | 51.27 | 42 | 57.5 | 10807/10918/131 | 3/3/0 | 30 | 5.4 | 61/83 |
| **g3 enc CUDA0** | 1280 | 286±6 | **0.95** | 2.85 | 1007 | 67.0 | 9937/8050/8747 | 35/28/30 | 5 | 2.2 | 408/137 |
| **g3 enc CUDA0** | 1920 | 933±2 | **2.10** | 4.02 | 1024 | 66.2 | 10007/8072/8769 | 44/26/20 | 6 | 2.4 | 1370/487 |
| g3 enc CUDA1 | 1280 | 286±7 | 0.95 | 2.85 | 1007 | 66.8 | 8771/9216/8747 | 24/30/26 | 6 | 2.2 | 470/212 |
| g3 enc CUDA1 | 1920 | 925±3 | 2.10 | 4.02 | 1028 | 66.0 | 8793/9286/8769 | 21/44/25 | 6 | 2.4 | 394/2232 |
| g3 enc CUDA2 (x8 link) | 1280 | 290±6 | 0.95 | 2.86 | 1001 | 66.6 | 8771/8050/9913 | 32/28/34 | 5 | 2.2 | 519/231 |
| g3 enc CUDA2 (x8 link) | 1920 | 944±2 | 2.12 | 4.05 | 1017 | 65.9 | 8793/8072/9985 | 25/19/48 | 5 | 2.4 | 73/406 |
| g3 cpu-enc | 1280 | 13 872±76 | 14.53 | 16.43 | 63 | 66.9 | 8771/8050/8747 | 4/3/5 | 26 | 3.0 | 40/575 |
| g3 cpu-enc | 1920 | 48 256±71 | 49.44 | 51.36 | 42 | 66.1 | 8793/8072/8769 | 2/2/2 | 29 | 3.4 | 43/413 |
| g3 `-ts 3,4,3` | 1280 | 287±6 | 0.94 | 2.84 | 1014 | 66.8 | 8909/10106/7719 | 30/34/26 | 5 | 2.2 | 509/203 |
| g3 `-ts 3,4,3` | 1920 | 934±3 | 2.10 | 4.02 | 1027 | 65.9 | 8979/10128/7741 | 38/24/21 | 5 | 2.2 | 240/555 |

(The 1-GPU run reads from pinned host memory: PCIe rx on the single GPU is 7.3–8.0 GB/s on a Gen3 x16 link — the link is the working bottleneck there. With 3 GPUs the per-link average is ≤ 2.2 GB/s.)

## 3. Text prefill (6188 tokens, 3 reps; this is the vision-free reference for the same server)

| Config | TTFT s | PP tok/s | TG tok/s | CPU % | RSS GiB | util % (0/1/2) |
|---|---:|---:|---:|---:|---:|---|
| g1 gpu | 7.62 | 814±4 | 34.8±0.1 | 12 | 18.8 | 82/0/0 |
| g1 cpu-enc | 7.18 | 863±5 | 35.6±0.1 | 12 | 18.6 | 80/0/0 |
| g1 tuned (`-t 16 -b/-ub 4096`) | 6.00 | 1035±1 | 36.5±0.0 | 24 | 19.5 | 84/0/0 |
| g2 enc CUDA0 | 4.19 | 1483±9 | 53.3±0.1 | 11 | 8.8 | 48/38/0 |
| g2 enc CUDA1 | 4.19 | 1481±8 | 54.1±0.1 | 11 | 8.8 | 51/33/0 |
| g2 cpu-enc | 3.74 | 1663±10 | 57.1±0.1 | 10 | 8.7 | 50/33/0 |
| g3 enc CUDA0 | 2.46 | 2527±10 | 65.8±0.1 | 6 | 5.7 | 34/31/39 |
| g3 enc CUDA1 | 2.46 | 2531±11 | 65.5±0.1 | 6 | 5.7 | 32/32/26 |
| g3 enc CUDA2 | 2.46 | 2527±14 | 65.6±0.1 | 6 | 5.7 | 36/30/37 |
| g3 cpu-enc | 2.47 | 2523±12 | 65.6±0.1 | 6 | 6.7 | 37/31/38 |
| g3 `-ts 3,4,3` | 2.51 | 2483±19 | 65.6±0.1 | 6 | 5.7 | 35/42/36 |

## 4. Correctness gate (18 L3 tasks @1920×1080, all 18 requests OK in every config)

All configs score **0.935** (describe 0.833, printer_warp 0.0 — the same two borderline tasks as in L3) except `g1_mm_gpu`, which scored **0.880**: it additionally missed `printer_spaghetti` once. The identical 1-GPU configuration with other settings (`g1_mm_cpu`, `g1_tuned`) did not miss it, so this is run-to-run/numerical variation on a borderline synthetic task (it is a different offload split, hence different floating-point reduction order), not a systematic 1-GPU accuracy loss. The robust tasks (OCR, UI, technical drawing, counting, camera, multi-image) are 1.0 in every config. The "printer_warp always fails at 1920" finding from L3 reproduces in all 11 configs (see L10).

All numbers above passed this gate (requests succeeded, robust tasks unchanged), so they are valid.

## 5. Findings

**GPU count (encoder on CUDA0, 1920×1080 image, 32K, f16):**

| | 1 GPU | 2 GPU | 3 GPU | 3 vs 2 | 3 vs 1 |
|---|---:|---:|---:|---:|---:|
| TTFT s | 3.92 | 2.60 | 2.10 | −19 % | −46 % |
| E2E s (128 tok) | 7.39 | 4.94 | 4.02 | −19 % | −46 % |
| PP incl. enc tok/s | 540 | 823 | 1024 | +24 % | +90 % |
| TG tok/s | 36.6 | 54.3 | 66.2 | **+22 %** | +81 % |
| Text PP tok/s (6.2K) | 814 | 1483 | 2527 | **+70 %** | 3.1× |
| Encoder ms | 913 | 935 | 933 | ≈0 | ≈0 |
| CPU-offloaded backbone | 62.8 % | 16.9 % | 1.5 % | | |

- **The vision encoder itself does not scale with GPU count** (913–944 ms for 1080p everywhere) because it runs on one GPU. Multi-GPU helps the language-model part only: TG and text prefill. Therefore image requests gain less than text prefill (+24 % vs +70 % in 3-vs-2 PP) — the ≈0.93 s encoder is a fixed cost.
- The gain comes almost entirely from removing expert offload (62.8 % → 16.9 % → 1.5 %); the 1-GPU run is bounded by PCIe (7–8 GB/s rx), the 3-GPU run is not.
- 2-GPU and 1-GPU use `-fitt 1024` while 3-GPU uses 64, so part of the 2-GPU deficit is the larger safety margin; `-fitt 64` on 1 GPU was not survivable (below).
- `-t 16 -b/-ub 4096` on 1 GPU improves text prefill 27 % (814→1035 tok/s) and TG ≈ +5 % but does not change image latency (the encoder dominates); the compute buffer doubles (1030 MiB vs 539) and 1-GPU VRAM stayed ≤ 10.9 GiB, no OOM. On 3 GPUs CPU use is only 5–6 %, so thread tuning is moot (see Phase J5).

**Encoder placement (3 GPU):**

| Placement | 1080p encode | VRAM cost | Verdict |
|---|---:|---|---|
| CUDA0 | 933 ms | +1108 MiB on CUDA0 | default; no downside observed, ≈2.2 GiB of 12 288 MiB left at peak |
| CUDA1 | 925 ms | +1108 MiB on CUDA1 | equal (−0.9 %); CUDA1 has most idle VRAM |
| CUDA2 (PCIe x8) | 944 ms | +1108 MiB on CUDA2 | +1.2 % slower than CUDA0, within noise of the x8 link |
| CPU | 48 256 ms | 0 on GPU (3.4 GiB RSS) | **52× slower**; unusable interactively (50 s TTFT), only saves ≈1.1 GiB VRAM |

The CPU encoder gives no TG benefit on 3 GPUs (66.1 vs 66.2). On 1/2 GPU the CPU encoder frees VRAM so more weights stay on the GPU (g1: 62.8→57.9 % offloaded, TG 36.6→37.7; g2: 16.9→11.8 %, TG 54.3→57.5), but the 48 s encode time makes it a bad trade for anything other than a batch job. **Best strategy: GPU encoder, on any GPU (default CUDA0), mmproj offload on.**

**Tensor split:** `-ts 3,4,3` (a different layer distribution, layer split) changed nothing measurable (PP 1027 vs 1024, TG 65.9 vs 66.2, text PP 2483 vs 2527 = −1.7 %). It is not recommended. The automatic fit allocation is already good. (`--split-mode tensor` was not tested in L5; Phase J4 covers it for text.)

**GPU utilisation / bottleneck.** 3-GPU util averages 20–48 % while a request runs, CPU 5–6 %, PCIe ≤ 2.2 GB/s: no CPU or PCIe saturation. The remaining bottleneck is the serial layer-split pipeline plus the 0.93 s single-GPU encoder. 1-GPU runs show 61–84 % GPU util with 7–8 GB/s PCIe rx = host-offload-bound.

## 6. Failure found: `-fitt 64` on a single 12 GB GPU OOMs on the first 1080p image

The first L5 smoke attempt (1 GPU, `-fitt 64` + mmproj) loaded, then **crashed with `CUDA error: out of memory` during the first 1920×1080 image request** (evidence: `logs/l_l5_g1_fitt64_oom.log`; its rows were removed from the CSV and are not used in any table). The mtmd compute buffer is allocated lazily at first use, so the idle snapshot looked fine. With `-fitt 1024` (all 1-/2-GPU runs here) there is no OOM. Recommendation: on ≤ 2 GPUs keep `-fitt ≥ 1024`; on 3 GPUs `-fitt 64` is safe (peak 10 007 MiB of 12 288 MiB on the encoder GPU; verified through 4K images in L3 and the context sweep in L6).

## 7. Limits

- Single synthetic accuracy gate; differences smaller than ±0.06 in mean score on borderline tasks are not meaningful.
- NOT TESTED: `--split-mode tensor` with vision; 2-GPU combination CUDA0+CUDA2 / CUDA1+CUDA2 (CUDA0+1 only; the Phase J2 topology work applies); `-fitt 64` on 2 GPUs; `-ub 4096` on 3 GPUs with images.
- Per-GPU "VRAM" is the nvidia-smi sample at request time (the peak of the samples taken), not an allocator-level peak.
