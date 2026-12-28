# Phase J5 — Batch and CPU Optimization (3 GPU)

Data: `results/phase_j/gpu_scaling.csv` (phase `J5`), logs `logs/phase_j5_*.log`, `logs/server_J5_*`; driver `tools/phase_j5.py`, aggregation `tools/phase_j_agg.py`. Base config: 3 GPU layer split, `-ngl auto -fitt 64`, `-fa on`, Q4_0 KV, `-c` = tested ctx, MTP off unless stated. 3 reps per point (needle depth rotating 10/50/90 %), all rows correctness-gated. Staged search (threads → micro-batch at 32K → logical batch → micro-batch at 128K → MTP micro-batch / threads), not a Cartesian product.

## 1. CPU threads (32K, `-b 2048 -ub 1024`)

| `-t` | MTP off: PP | TG-long | TG-short | CPU util % | MTP-3: PP | TG-long | TG-short |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 3398 | 61.6 | 66.6 | 6.6 | 2339 | 102.0 | 117.8 |
| 6 | 3407 | 61.4 | 66.6 | 7.1 | 2348 | 101.1 | 117.2 |
| 8 | 3409 | 61.5 | 66.6 | 7.5 | – | – | – |
| 10 | 3415 | 61.6 | 66.5 | 8.0 | 2351 | 100.6 | 117.0 |
| 16 | 3416 | 61.2 | 66.2 | 9.3 | – | – | – |
| 20 | 3398 | 61.6 | 66.7 | 10.7 | 2320 | 101.8 | 117.2 |

**Threads no longer matter**: all values lie inside run-to-run noise (PP sd ≈ 80 tok/s, i.e. 2.4 %; TG ±0.3). With every expert on GPU the CPU only drives kernels (6–12 % total CPU utilisation), and **system-memory bandwidth no longer affects inference** (only the lazily mapped PLE rows and `token_embd` touch host RAM). This is the opposite of the 1-GPU case (Phase I: `-t 16` best, host experts). Not tested for NUMA/affinity (single socket). Decision: keep `-t 6` (lowest CPU load that is equal-best; 4 would also be fine).

## 2. Micro-batch (`-ub`) and batch (`-b`)

32K context, `-t 6`:

| `-b` / `-ub` | PP tok/s | vs ub1024 | TG-long | TTFT s | GPU W | VRAM peak (MiB) |
|---|---:|---:|---:|---:|---:|---|
| 2048 / 512 | 3036 | −10.8 % | 61.4 | 9.8 | 334 | 8079/7208/7959 |
| 2048 / 1024 | 3404 | ref | 61.2 | 8.7 | 324 | 8245/7406/8157 |
| **2048 / 2048** | **3523** | **+3.5 %** | 61.5 | 8.4 | 309 | 8621/7846/8598 |
| 4096 / 2048 | 3525 | +3.5 % | 61.2 | 8.4 | 308 | 8621/7846/8598 |
| 8192 / 2048 | 3520 | +3.4 % | 61.5 | 8.4 | 309 | same |
| 4096 / 4096 | 3161 | −7.1 % | 61.2 | 9.4 | 285 | 9401/8754/9505 |
| 8192 / 8192 | **load fails: CUDA OOM** | – | – | – | – | – |

128K context, `-t 6`:

| `-b` / `-ub` | PP tok/s | vs ub1024 | TG-long | TTFT s | VRAM free after load (MiB) | VRAM peak (MiB) |
|---|---:|---:|---:|---:|---|---|
| 2048 / 512 | 2907 | −14.2 % | 56.2 | 40.7 | 3302/4105/3422 | 8641/7836/8521 |
| 2048 / 1024 | 3390 | ref | 56.3 | 34.9 | 3002/3773/3090 | 8955/8182/8867 |
| **2048 / 2048** | **3753** | **+10.7 %** | 56.2 | **31.6** | 2386/3093/2410 | 9601/8892/9578 |
| 4096 / 4096 | 3713 | +9.5 % | 55.9 | 31.9 | 1508/2085/1404 | 10494/9914/10599 |
| 8192 / 8192 | 2098 | −38 % | 54.5 | 56.4 | 194/205/4156 | 11881/11870/7917 |

- **Best: `-b 2048 -ub 2048`** (PP +3.5 % at 32K, +10.7 % at 128K, TTFT 34.9 → 31.6 s) with ≈2.4 GiB free per GPU after load (peak ≥ 2.6 GiB headroom at 128K). The logical batch (`-b`) above the micro-batch has no effect (2048/4096/8192 identical).
- `-ub 4096` costs 1.2–2.0 GiB more compute buffer per GPU (2.4–2.6 GiB each) for no gain; `-ub 8192` makes `-fitt` move layers (CUDA2 only gets 4739 MiB of model, others ~8.4 GiB), leaves 194 MiB free on two GPUs and is 38 % slower; at 32K it does not even load. So **8192 is not usable**.
- `-ub 512` (the Phase I 2-GPU agent setting, chosen there to make room for MTP) is the slowest: −11…−14 % PP.

## 3. MTP-3 micro-batch (128K, Q4_0 KV)

| `-ub` | PP | TG-long | TG-short (digits, flagged) | Alloc (model MiB per GPU) | Free after load (MiB) | VRAM peak (MiB) |
|---:|---:|---:|---:|---|---|---|
| 512 | 2116 | 92.3 | 116.3 | 7581/6641/8003 | 3304/4109/2106 | 8645/7838/9871 |
| 1024 | 2150 | 92.5 | 116.5 | 7581/6641/8003 | 3002/3775/1432 | 8961/8186/10573 |
| 2048 | 1631 | 94.6 | 119.9 | 10176/10145/1903 | 106/229/8790 | 11893/11766/3279 |

With MTP the sweet spot is `-ub 512…1024` (PP +1.6 % at 1024, but only 1.4 GiB left on CUDA2 after load; peak headroom 1.7 GiB). At `-ub 2048` the fit logic gives the MTP head GPU2 very little and loads CUDA0/1 to the brim (106/229 MiB free) → PP −23 %, unsafe. **MTP profile keeps `-ub 512`** (largest margin; 0.3–1.6 % off best). Note: MTP prefill is intrinsically slower than non-MTP prefill (2116–2150 vs 3390–3753 tok/s at 128K) — see J6.

## 4. Conclusions / answers

- **Best thread count**: any of 4–20 (use 6). Memory bandwidth/CPU are not limiting once experts are on GPU.
- **Best batch / micro-batch (MTP off)**: `-b 2048 -ub 2048`. **With MTP**: `-b 2048 -ub 512`.
- **GPU layer allocation**: automatic (J4). Larger `-ub` shifts compute buffers and can trigger layer re-balancing (8192) — always re-read the allocation log.
- **Host memory configuration**: nothing to tune; RSS 8–12 GiB (PLE lazy map + pinned embedding), CPU 6–12 %.
- Gain attributable to parameter tuning (MTP off, 128K): PP 3390 → 3753 (+10.7 %); vs J2 untuned `-ub 1024`. vs the 2-GPU MTP-off 128K baseline (PP 1559): total ×2.4, of which GPU scaling+residency ×2.17 and parameters ×1.11.

## 5. NOT TESTED

`-ub 8192` at 128K after manual `-ts` rebalancing; `-b`/`-ub` with MTP at 32K; NUMA/CPU pinning; `-tb` (batch-threads) separately from `-t`.
