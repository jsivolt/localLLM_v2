# Phase J2 — GPU Scaling Benchmark

Host AI-06 · Qwen4-35B-A3B UD-Q4_K_M · llama.cpp `22089e2b` (unchanged) · data: `results/phase_j/gpu_scaling.csv` (162 valid rows, all correctness-gated), `tensor_allocation.csv`, `power_thermal.csv`. Harness: `tools/phase_j.py` / `phase_j2.py`, run under `tools/gpumon.py` (abort at ≥83 °C, new Xid/AER, GPU drop — never triggered).

## 1. Method (identical for every configuration)

- One server per context, `-c` = tested context, `--split-mode layer`, `-fa on`, Q4_0 KV, `-t 6 -b 2048 -ub 1024`, `--load-mode none`, MTP **off**, `--cache-ram 0`, `-np 1`.
- Needle test: real-text fill = 90 % of context + 1000 tokens; needle depth rotates 10 / 50 / 90 % across the 3 repetitions (so each depth is hit **once**, each config is run 3×; J7 will do 3×3). Pass = exact needle value returned.
- PP = prompt tokens / TTFT (needle request). TG-long = decode speed after the long prompt. TG-short = 200-token generation from a short prompt.
- Power = sum of the GPUs' `nvidia-smi` board power sampled during the request (GPU only; CPU/system not included).
- Perplexity: **NOT TESTED** in J2 (planned in J7).
- Single-GPU rows use `-ub 1024`, which is **not** the Phase I tuned single-GPU recipe (`-t 16 -b/-ub 4096`, no `-ctk`); the tuned recipe was measured separately (§3) and is the right 1-GPU reference.

## 2. Main results (mean of 3 reps; every row `ok=1`)

| Config | Ctx | PP tok/s | TG-long | TG-short | TTFT s | E2E s | GPU W (avg, tg_short / needle) | Tmax °C |
|---|---|---:|---:|---:|---:|---:|---|---:|
| 1 GPU (g0) | 16K | 566 | 39.3 | 40.8 | 26.3 | 28.4 | 129 / 117 | – |
| 1 GPU (g0) | 32K | 584 | 38.0 | 40.5 | 50.7 | 52.9 | 129 / 118 | – |
| 1 GPU (g0) | 64K | 574 | 36.7 | 39.9 | 104 | 106 | 128 / 120 | – |
| 1 GPU (g0) | 128K | 545 | 34.4 | 39.2 | 217 | 219 | 127 / 120 | 64 |
| 2 GPU (g0+g1) | 16K | 2556 | 63.7 | 67.6 | 5.8 | 7.1 | 205 / 254 | 69 |
| 2 GPU (g0+g1) | 32K | 2551 | 61.2 | 67.2 | 11.7 | 13.0 | 204 / 261 | – |
| 2 GPU (g0+g1) | 64K | 2513 | 58.8 | 67.1 | 23.8 | 25.2 | 205 / 271 | – |
| 2 GPU (g0+g1) | 128K | 1559 | 53.1 | 63.3 | 75.9 | 77.4 | 197 / 217 | – |
| **3 GPU auto** | 16K | **3168** | 63.6 | 66.5 | 4.7 | 6.0 | 203 / 294 | 64 |
| **3 GPU auto** | 32K | **3406** | 61.1 | 66.0 | 8.7 | 10.1 | 204 / 322 | – |
| **3 GPU auto** | 64K | **3478** | 58.9 | 65.9 | 17.2 | 18.5 | 205 / 347 | – |
| **3 GPU auto** | 128K | **3389** | **56.2** | 66.1 | 34.9 | 36.4 | 207 / 364 | 73 |

Reproducibility: the 2-GPU baseline reproduces the Phase I numbers within ~1 % (16K 2556 vs 2582, 32K 2551 vs 2563, 64K 2513 vs 2523, 128K 1559 vs 1561; TG 63.7/61.2/58.8/53.1 vs 64.2/61.5/59.3/53.6). Run-to-run spread of PP is < 1 % inside a configuration (needle positions are statistically indistinguishable).

## 3. Per-GPU consistency (single GPU)

| Card | ctx | PP (`-ub 1024`) | TG-long | TG-short | PP, Phase I recipe (32K, `-t16 -ub4096`) | TG-long / short (recipe) |
|---|---|---:|---:|---:|---:|---:|
| GPU0 (x16) | 16K / 32K | 566 / 584 | 39.3 / 38.0 | 40.8 / 40.5 | 1185 | 37.4 / 39.5 |
| GPU1 (x16) | 16K / 32K | 560 / 586 | 39.1 / 38.3 | 40.7 / 40.8 | 1188 | 40.0 / 42.8 |
| GPU2 (**x8**, MSI) | 16K / 32K | 468 / 484 | 37.3 / 37.0 | 38.7 / 39.4 | 1036 | 39.3 / 42.1 |

GPU0 and GPU1 are equivalent. GPU2 is **~17 % slower in PP (−13 % with the tuned recipe)** — single-GPU PP is dominated by streaming the ~10.7 GiB of host-resident experts over PCIe (H2D 8.1–8.8 GB/s on x16 vs 6.3–6.7 GB/s on x8, see J1). TG is within ~3 % because decode touches only the active experts.

## 4. Two-GPU combinations

| Pair | 32K PP | 32K TG-long | 128K PP | 128K TG-long |
|---|---:|---:|---:|---:|
| g0+g1 (x16+x16) | 2551 | 61.2 | 1559 | 53.1 |
| g0+g2 | 2527 | 60.5 | 1536 | 52.7 |
| g1+g2 | 2604 | 61.4 | 1540 | 52.9 |

All pairs are within ±3 % (noise-level; no pair is clearly best). With no P2P (all pairs "NODE") every layer-boundary transfer is host-staged for every pair, so the x8 link of GPU2 is not a visible bottleneck for two-GPU layer split (the hidden-state traffic per token is tiny).

## 5. Three-GPU layer allocation

| Allocation | 32K PP | 32K TG-long | 128K PP | 128K TG-long | VRAM (MiB, 128K) |
|---|---:|---:|---:|---:|---|
| auto (`-ngl auto`) | 3406 | 61.1 | 3389 | 56.2 | 8955 / 8182 / 8867 |
| balanced `-ts 1,1,1` | 3390 | 61.4 | 3385 | 56.3 | 8441 / 8696 / 8867 |
| custom `-ts 4,4,3` (less on x8 card) | 3423 | 61.2 | 3413 | 56.3 | 9557 / 9124 / 7323 |

`-ts` is supported by this build. Differences are ≤ 0.7 % — **no measurable gain from asymmetric allocation** (J4-C will re-check with more reps). Auto allocation is already near-optimal.

## 6. Scaling

"Efficiency" = measured speed-up ÷ ideal speed-up (N₂/N₁). Because the 1-GPU run keeps ~10.7 GiB of experts in host RAM and the 2-GPU run starts spilling at 128K, the PP "efficiency" mixes true parallelism with the removal of host offloading, so values >100 % are expected and are **not** parallel-speed-up.

PP, speed-up (efficiency) — 1 GPU reference = J2 row (`-ub 1024`); for 32K also against the tuned recipe (1185):

| Ctx | 1→2 GPU | 2→3 GPU |
|---|---|---|
| 16K | 4.52× (226 %) | 1.24× (83 %) |
| 32K | 4.37× (218 %); vs tuned 1185: 2.15× (108 %) | 1.34× (89 %) |
| 64K | 4.38× (219 %) | 1.38× (92 %) |
| 128K | 2.86× (143 %) | **2.17× (145 %)** |

TG-long:

| Ctx | 1→2 GPU | 2→3 GPU |
|---|---|---|
| 16K | 1.62× (81 %) | 1.00× (67 %) |
| 32K | 1.61× (81 %) | 1.00× (67 %) |
| 64K | 1.60× (80 %) | 1.00× (67 %) |
| 128K | 1.54× (77 %) | 1.06× (71 %) |

Interpretation: layer split runs the GPUs in sequence for decode, so the 2→3 GPU TG gain is ≈0 wherever the 2-GPU config had no host spill (≤64K) and only +6 % at 128K (where 2-GPU spills ~773 MiB of experts). The 3rd GPU's value is **PP** (+24 % … +38 % at ≤64K from pipelined micro-batches and larger resident share) and **eliminating the 128K spill (+117 % PP)**.

## 7. Performance per watt (GPU board power only)

| Config | Ctx | TG-short tok/s | W | tok/s/W | PP tok/s | W (needle) | PP tok/s/W |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 GPU | 32K | 40.5 | 129 | 0.314 | 584 | 118 | 4.9 |
| 2 GPU | 32K | 67.2 | 204 | 0.329 | 2551 | 261 | 9.8 |
| 3 GPU | 32K | 66.0 | 204* | 0.324 | 3406 | 322 | 10.6 |
| 1 GPU | 128K | 39.2 | 127 | 0.309 | 545 | 120 | 4.5 |
| 2 GPU | 128K | 63.3 | 197 | 0.321 | 1559 | 217 | 7.2 |
| 3 GPU | 128K | 66.1 | 207* | 0.319 | 3389 | 364 | 9.3 |

\*In short decode the third GPU mostly idles at its higher idle power (~18–23 W for GPU2 vs 6–10 W), so decode efficiency is flat (~0.32 tok/s/W) across 1–3 GPUs; prefill efficiency doubles from 1 to 3 GPUs. Peak 3-GPU benchmark power 392 W (GPU-only), max temperature 73 °C, no throttling or Xid.

## 8. Resources

- **Per-GPU VRAM (128K, 3 GPU)**: 8955 / 8182 / 8867 MiB (≈3 GiB free each). 2-GPU at 128K is ~11.8 GiB per card, i.e. full.
- **Utilisation (needle phase)**: 3-GPU 53–80 % per card (sequential pipeline stalls); 2-GPU 41–77 %; 1-GPU 91–99 %. Decode: ~30 % per card at 3 GPUs.
- **Host RSS at 128K**: 11.9 GiB (3 GPU; this is PLE lazy-map + KV-independent runtime), 12.3 GiB (2 GPU), 22.9 GiB (1 GPU). CPU utilisation during prefill ~7 % (of 20 threads) with 3 GPUs; 1-GPU decode 31 % (thread-bound expert offload).
- **CPU expert offloading** (from load logs, `tensor_allocation.csv`): 1 GPU ≈ 10.5–11.6 GiB of experts in host RAM; 2 GPU 0 MiB ≤64K, **773 MiB at 128K**; 3 GPU 0 MiB at every tested ctx.
- **PCIe traffic**: sampled with `nvidia-smi dmon` at 1 s granularity, recorded per GPU in the CSV (`pcie_rx*/tx*`). 1-GPU prefill streams ~8.3–8.7 GB/s RX on x16 (6.6–6.8 on x8) = saturated host→GPU expert transfer. 3-GPU prefill shows 0.3–4.3 GB/s RX bursts (layer-boundary activations + KV), i.e. the link is not saturated. 1-s sampling under-reports short bursts; treat as indicative only. PCIe link generation under load was only observed on GPU0 (Gen3 x16).

## 9. Findings

1. Scaling GPU count is only partially about parallelism: the 1→2 jump is mostly moving experts from host to VRAM; the 2→3 jump is mostly removing the remaining 128K spill plus pipelining.
2. 3-GPU PP is flat (3.17–3.48 k) across 16K→128K; 2-GPU collapses at 128K. 3-GPU 128K TTFT 34.9 s vs 75.9 s.
3. TG (MTP off) is unchanged by the third GPU at ≤64K; expect the third GPU to matter for MTP workloads (J6).
4. Asymmetric `-ts` and different GPU pairs give no measurable benefit (all within noise).
5. GPU2 on x8 is only visible in single-GPU expert-offload mode.

## 10. NOT TESTED in J2

Perplexity; true repeat of each needle depth ×3 (J7); `-sm tensor` / `-sm row` (J4-B); NCCL (not present); threads/batch sweep (J5); MTP (J6). PCIe generation under load on GPU1/GPU2 (benchmarks load one config at a time, only GPU0 observed under single-GPU load).
