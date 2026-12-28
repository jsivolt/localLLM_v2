# Phase J3 — Full GPU Weight Residency

Data: `results/phase_j/tensor_allocation.csv` (54 rows, parsed from `-lv 4` allocation logs: `load_tensors`, `llama_kv_cache`, `sched_reserve`), `j3_residency.csv` (sanity generations), logs `logs/server_J3_*.log`. Driver: `tools/phase_j3.py`, `phase_j3b.py`. Same model, same llama.cpp commit; PLE left at default lazy loading throughout.

## 1. Model composition (re-confirmed from GGUF + load logs)

| Item | Size |
|---|---:|
| PLE tensor (`CPU_Mapped` lazy buffer, never offloaded) | 10,986.6 MiB = 10.73 GiB |
| `token_embd` input embedding (`CUDA_Host`, pinned, by design) | 333.4 MiB |
| Non-PLE weights on GPU (3-GPU auto): 7581.0 + 6640.6 + 7436.2 | 21,657.8 MiB |
| **Non-PLE total** (GPU + token_embd) | **21,991 MiB = 21.47 GiB** (task figure 21.5 GiB ✔) |
| MTP head (+566 MiB, lands on CUDA2) | 22,557.6 MiB non-PLE total with MTP = 22.03 GiB |

## 2. Buffer-by-buffer (3 GPU, `-ngl auto -fitt 64`, 128K, Q4_0 KV, MTP off)

| Buffer | Size (MiB) |
|---|---:|
| CUDA0 model | 7581.0 |
| CUDA1 model | 6640.6 |
| CUDA2 model | 7436.2 |
| CUDA_Host model (token_embd) | 333.4 |
| CPU_Mapped model (PLE, lazy) | 10,986.6 |
| CPU expert buffer | **0** |
| KV cache (CUDA0/1/2) | 270 / 360 / 270 = 900 |
| Compute buffers (CUDA0/1/2 + host) | 625 / 690 / 689 + 360 |
| Layers offloaded | 42/42 |
| Free VRAM after load (CUDA0/1/2) | 3002 / 3773 / 3090 |

Runtime peak VRAM during a ≥90 % full 128K prompt (nvidia-smi): 8955 / 8182 / 8867 MiB (J2). Allocation logs, not nvidia-smi, were used for the residency verdicts.

## 3. Allocation-flag matrix (3 GPU, 128K)

| Setting | KV | Result (identical allocation unless noted) | Free after load (MiB) |
|---|---|---|---|
| `-ngl auto -fitt 64/128/256/512/1024` | q4_0 | identical, 0 experts on host | 3002 / 3773 / 3090 |
| `-ngl all -fit off` | q4_0 | identical | 3002 / 3773 / 3090 |
| `-ngl auto -fit off` | q4_0 | identical | 3002 / 3773 / 3090 |
| `-ngl auto -fitt 64/256/1024/2048` | f16 | identical, 0 experts on host | 2572 / 3115 / 2660 |
| `-ngl all -fit off` | f16 | identical | 2572 / 3115 / 2660 |
| MTP-3, `-ub 512`, `-fitt 64` | q4_0 | + 566 MiB on CUDA2; 0 on host | 3304 / 4109 / 2106 |
| MTP-3, `-ub 512` | q8_0 | 0 on host | 3064 / 3789 / 1866 |
| MTP-3, `-ub 512` | f16 | 0 on host | 2874 / 3451 / 1676 |
| MTP-3, f16, **`-fitt 3072`** | f16 | fit starts moving layers: 918 MiB experts to host | 3018 / 3103 / 3462 |
| MTP-3, f16, `-fitt 3584` | f16 | 2604 MiB experts to host | 3496 / 3751 / 3978 |
| MTP-3, f16, `-fitt 4096` | f16 | 3905 MiB experts to host | 4008 / 4073 / 4440 |

Fit targets 64–1024 MiB (and 2048 MiB with f16) never change anything: slack is larger than the target. Fit only starts pushing expert tensors to host RAM when the target exceeds the smallest free margin (≈1.7 GiB on CUDA2 with MTP+f16 → ≥3 GiB target). `-fitt` takes a per-device list in this build; not needed. Conclusion: use `-fitt 64` (or default); larger targets only reintroduce host offload.

## 4. Verdicts (required answers)

1. **All non-PLE weights GPU-resident?** **Yes.** 42/42 layers offloaded; 21,658 MiB of backbone/expert/shared-expert/attention-SSM weights sit in CUDA0–2 model buffers. The only non-PLE bytes outside VRAM are the 333 MiB `token_embd` pinned CUDA_Host buffer (input embedding lookup runs on host by design in llama.cpp — also true in the 2-GPU and 1-GPU profiles) and the PLE (kept lazy as required).
2. **Experts still in host RAM?** **No** — 0 MiB at 16K–256K with Q4_0 KV, and at 128K with q8_0/f16 KV (with or without MTP). For comparison: 2 GPU = 0 ≤64K, 773 MiB at 128K (1480 MiB with MTP-3); 1 GPU = 10.5–12.1 GiB (10,705 MiB at 32K).
3. **MTP fully resident?** **Yes.** +566 MiB on CUDA2 (8002.6 MiB); total non-PLE 22.03 GiB; no host experts. 2-GPU needs 1480 MiB of host experts for MTP-3 @128K.
4. **128K needs host offloading?** **No** on 3 GPUs (all KV types, MTP on/off). The 2-GPU `-ngl all -fit off` at 128K fails with a CUDA OOM (cudaMalloc 882 MiB) — 2 GPUs cannot hold it.
5. **Margin.** Free VRAM after load (CUDA0/1/2, MiB): q4_0 no MTP 3002/3773/3090; MTP-3+q4_0 3304/4109/2106; MTP-3+q8_0 3064/3789/1866; MTP-3+f16 2874/3451/1676 (tightest: CUDA2). Measured peak VRAM with a ~118K-token prompt (MiB of 12,288): q4_0 no-MTP 8955/8182/8867; f16 no-MTP 9387/8842/9299; MTP-3 q4_0 8645/7838/9871; MTP-3 q8_0 8885/8158/10111; MTP-3 f16 9077/8498/10303. **Minimum runtime headroom ≈ 1.9 GiB (CUDA2, MTP-3 + f16 KV)**; ≈2.4 GiB for q4_0 MTP-3. No OOM, no corruption in any run.

## 5. Correctness-gated sanity runs

Each case ran a short generation (and for the full-window rows a ~118K-token needle@50 % request): all outputs valid, needle found. These are residency sanity checks (1 rep), **not** J6/J7 results.

| Case (128K, 3 GPU) | PP tok/s (118K prompt) | TG tok/s | draft acc. | Power W | Peak VRAM MiB |
|---|---:|---:|---|---:|---|
| q4_0, MTP off (J2) | 3404 | 56.2 | – | 365 | 8955/8182/8867 |
| f16, MTP off | 3432 | 57.3 | – | 361 | 9387/8842/9299 |
| q4_0, MTP-3, `-ub 512` | 2110 | 92.3 | 61/63 | 310 | 8645/7838/9871 |
| q8_0, MTP-3, `-ub 512` | 2101 | 91.3 | 60/63 | 310 | 8885/8158/10111 |
| f16, MTP-3, `-ub 512` | 2159 | 93.9 | 60/63 | 311 | 9077/8498/10303 |

Observations to carry into J6/J7 (not conclusions): MTP-3 roughly +60 % TG at 118K prompt but −37 % PP at `-ub 512` (vs `-ub 1024` no-MTP; the `-ub` difference is confounded); f16 KV at 128K costs nothing measurable in PP/TG versus q4_0 here (3 GiB more VRAM, all still resident). Phase I 2-GPU MTP-3 128K reference: PP 915, TG 82.0.

## 6. Larger context (load + short generation only)

| Ctx | KV (q4_0) | Experts on host | Free after load (MiB) | Peak VRAM (MiB) | TG short |
|---|---:|---:|---|---|---:|
| 192K | 1350 | 0 | 2536 / 3261 / 2624 | 9395 / 8668 / 9307 | ~66 |
| 256K | 1800 | 0 | 2066 / 2747 / 2154 | 9865 / 9182 / 9777 | ~66 |

Both load fully resident and generate valid text. A full-window fill, needle and PPL at 192K/256K are **NOT TESTED** (J7 optional, experimental only).

## 7. Conclusions

- Full non-PLE GPU residency is achieved on 3 × 12 GB with large margin; the host-expert problem is solved for every context up to 256K (q4_0) and 128K with any KV type, with MTP.
- The residual host traffic is only the lazily mapped PLE rows and the pinned token embedding.
- The 128K 2-GPU → 3-GPU PP gain (1559 → 3389 tok/s) is directly explained by removing the 773 MiB (1480 MiB with MTP) expert spill.
- Safe fit target: 64 MiB. Do not raise `-fitt` above ~2 GiB on 3 GPUs; at ≥3 GiB layers are moved to host with no benefit.
