# Phase J — Summary: GPU Scaling & Inference Architecture (2 → 3 × RTX 3060)

Host AI-06 · Qwen4-35B-A3B UD-Q4_K_M · llama.cpp 22089e2b (unchanged) · driver/CUDA/model/quant unchanged · no GPU clock/voltage/power/BIOS change.

**Status: J1–J8 complete. Production service NOT switched** — it is the unchanged Phase I `agent` profile (2-GPU, q4_0 KV, MTP-3) on `0.0.0.0:8090`, restarted after testing (health 200, canary PASS). A switch needs your confirmation (§6).

| Phase | Result | Report |
|---|---|---|
| J1 Hardware validation | **PASS** — 3 GPUs, 0 VRAM errors, 0 Xid | `phase_j1_hardware_validation.md` |
| J2 GPU scaling | DONE (1/2/3 GPU × 16K–128K, 3 reps, correctness-gated) | `phase_j2_gpu_scaling_benchmark.md` |
| J3 Weight residency | DONE — all non-PLE weights on GPU | `phase_j3_gpu_weight_residency.md` |
| J4 Architecture | DONE — layer split auto wins; tensor split 2.5–4× slower (no NCCL) | `phase_j4_inference_architecture.md` |
| J5 Batch / CPU | DONE — threads irrelevant; `-ub 2048` for MTP-off, 512 for MTP | `phase_j5_batch_cpu_optimization.md` |
| J6 MTP | DONE — N=0..6; best N=2 (agent) / 3 (speed) | `phase_j6_mtp_optimization.md` |
| J7 KV / context | DONE — f16 best at 128K; 192K/256K experimental | `phase_j7_context_optimization.md` |
| J8 Stability | DONE — 34-min stress 0 transport errors, 7 restarts, integrity 0 errors | `phase_j8_stability_validation.md` |

CSVs: `results/phase_j/{gpu_scaling,tensor_allocation,mtp_benchmark,context_benchmark,power_thermal}.csv` (+ `ppl,stability,restart,j3_residency`). Config: `configs/optimal_config.phase_j.json` (profiles) — production `optimal_config.json` untouched (backup `optimal_config.pre_phase_j.json`; earlier preliminary file kept as `optimal_config.phase_j.prelim_J1-J3.json`).

## 1. Performance comparison (same model, text, protocol; Phase I values re-measured in J2 within ≈1 %)

| Configuration | Phase I (PP / TG) | Phase J 3 GPU (PP / TG) | PP Δ | TG Δ |
|---|---|---|---|---|
| 1 GPU, 32K, MTP off | 1186 / 39.8 | 1185 / 37.4–40.0 (tuned single GPU, unchanged) | 0 | 0 |
| 16K, MTP off, q4_0 KV | 2582 / 64.2 | 3168–3221 / 63.4–63.6 | +23…25 % | ±0 |
| 32K, MTP off, q4_0 | 2563 / 61.5 | 3406–3434 / 61.1–61.4 | +33…34 % | ±0 |
| 64K, MTP off, q4_0 | 2523 / 59.3 | 3478–3489 / 58.9–59.2 | +38 % | ±0 |
| 128K, MTP off, q4_0 (ub 1024) | 1561 / 53.6 | 3389–3393 / 56.2–56.5 | **+117 %** | +5 % |
| 128K, MTP off, **f16, ub 2048** (long_context_3gpu) | – | **3824 / 57.4** | **+145 %** | +7 % |
| 128K, MTP-3, q4_0 | 915 / 82.0 | 2117 / 91.0 | **+131 %** | +11 % |
| 128K, **MTP-2, f16** (agent_3gpu) | – | 2169 / 87.1 (short answers: 106.3) | +137 % | +6 % (vs MTP-3 baseline) |
| Speed 16K, MTP-3 | long TG ≈101 / short 107.6 | (J8 smoke) short 119.7, long/tool 105–110 | – | ≈ +11 % short |

### Where the gain comes from (128K, MTP off)
| Source | Effect |
|---|---|
| GPU scaling (pipelined prefill; same configuration, no spill at ≤ 64K) | PP **+24 % (16K) … +38 % (64K)**; TG ±0 — layer split decodes serially, so a 3rd GPU does not speed up decode |
| Full GPU residency (removes the 773 MiB host-expert spill 2 GPUs need at 128K) | the extra ≈ **+57 %** PP at 128K (1561 → 3389 vs ≈ 2150 expected from scaling alone), TG +5 % |
| Parameter tuning (`-ub 2048`, f16 KV; threads/batch no effect) | PP +12.8 % at 128K (3389 → 3824); +3.5 % at 32K |
| MTP (N=2..3, on real code/tool work) | **TG +47 … +55 %** (66.3 → 97.8–102.6 code; 67 → 98–100 tool), e2e code 12.2 → 8.9 s; costs cold prefill (128K PP 3824 → 2169, TTFT 31 → 56 s); immediate break-even for cached/short prompts |

Scaling efficiency (J2, prefill PP, MTP off): 1→2 GPU ≈ 2.1× at 32K (1186 → 2563, super-linear because the 1-GPU case offloads experts); 2→3 GPU = 1.34× at 32K (67 % efficient) and 2.17× at 128K (spill removed). Decode TG efficiency ≈ 0 (serial layer split). Performance/Watt see J2 report.

## 2. Answers to the eight Phase J questions

1. **Gain from the 3rd GPU:** PP +24 % (16K) to +38 % (64K); **+117 % at 128K** (+137 % PP with MTP, TG +11 % at MTP-3). Decode speed without MTP is unchanged (+0–7 %). 128K TTFT 76 s → 35 s (MTP off).
2. **Expert offloading solved?** **Yes.** 0 MiB of experts in host RAM for 16K–256K and every KV type, with and without MTP (the 2-GPU spill: 773 MiB at 128K, 1480 MiB with MTP-3). Only the PLE (10.7 GiB, CPU_Mapped lazy) and a 333 MiB pinned `token_embd` stay on the host by design. Minimum VRAM headroom of the recommended profiles: 1.7 GiB (CUDA2, MTP + f16) – 2.0 GiB.
3. **Best architecture:** **layer split, `-ngl auto -fitt 64`, automatic 42/42-layer allocation** (asymmetric `-ts` and device-order changes give 0 to −10 % PP; tensor split is 2.5–4× slower — no NCCL, host-staged AllReduce, 2-GPU tensor split OOMs at load; row split unsupported).
4. **Best MTP setting:** **N=2 for the agent** (97.8 code / 98.3 tool TG, 89 % acceptance; N=3 is only +2–4 % faster with 81 % acceptance), **N=3 for speed**, N=4–6 no gain. MTP-3 is no longer the best agent choice. A first reading that MTP lowers hard-code correctness was **not confirmed** by the controlled experiment (J6d: `expr_eval` ≈ 55–60 % with MTP OFF too).
5. **Best 128K KV:** **f16** — fastest (+1–2 %), highest fidelity, fits with ≥ 1.7 GiB headroom, 0 host offload, needle 9/9 and tool 3/3. PPL differences between f16/q8_0/q4_0 ≤ 0.4 % (inside the error bars).
6. **Larger context:** 192K and 256K load fully on GPU and pass 11/12 needle rows (q4_0/q8_0, 1 rep per depth; one 192K q4_0 sequence error). Experimental only; PPL/MTP/stress beyond 128K NOT TESTED. Cold fill 55–77 s.
7. **New bottlenecks:** (a) layer-split decode is serial (≈ 40 % GPU util each) → TG capped ≈ 66 tok/s (MTP off); (b) MTP prefill is slower (PP ≈ 2100–2300 vs 3400–3800), so cold 128K fills cost 56 s; (c) no P2P/NCCL, host-staged transfers, GPU2 on x8 (only visible in 1-GPU offload); (d) VRAM headroom on CUDA2 with MTP (+566 MiB) limits `-ub` to 512. **Not** bottlenecks any more: CPU threads (4–20 identical, CPU 6–12 %) and host memory bandwidth.
8. **Worth making the 3-GPU profile the production default?** **Yes, recommended** — it removes the 128K expert spill, doubles 128K prefill, raises MTP decode, and was stable in a 34-min mixed stress (0 transport errors, 0 Xid, ≤ 72 °C, 337 W peak GPU power vs 850 W PSU), 7 restart cycles and a 0-error VRAM recheck. Caveats: single-shot hard-code quality is unchanged (~55 % on `expr_eval`), real OpenCode agent validation (Phase I6) and remote LAN/ZeroTier use of the new profile are NOT TESTED.

## 3. Recommended profiles (`configs/optimal_config.phase_j.json`)
| Profile | Settings | Use |
|---|---|---|
| **agent_3gpu** (recommended default) | 128K · f16 KV · MTP-2 · `-ub 512` · cache-ram 8 GiB | OpenCode agent |
| long_context_3gpu | 128K · f16 KV · MTP off · `-ub 2048` | long cold prompts, MTP-off fallback (PP 3824, TTFT 31 s) |
| speed_3gpu | 16K · f16 KV · MTP-3 · `-ub 512` | fastest decode (short ctx) |
| extended_context_3gpu | 192K · q8_0 KV · MTP off · `-ub 1024` (256K option) | EXPERIMENTAL |
| agent_2gpu / single_gpu | Phase I profiles, unchanged | fallbacks (GPU failure, PSU limit) |

Start any of them: `CFG=configs/optimal_config.phase_j.json PORT=<p> scripts/start_inference.sh <profile>` (API key + startup canary included; add `HOST=127.0.0.1` for local-only).

## 4. Hardware and risks
* GPU2 on PCIe x8 (no effect under layer split); no P2P; all 3 GPUs at ≤ 72 °C, ≤ 120 W each in inference (integrity test ≤ 118 W).
* 850 W PSU confirmed by you; model/age unknown. Real workloads peak ≈ 340 W GPU. Avoid CPU burn + 3-GPU synthetic worst-case.
* Firmware reports AER unsupported; Xid count (0) is the error signal.
* MTP trades cold-prefill speed for decode speed; use `long_context_3gpu` for single huge prompts with short answers.

## 5. NOT TESTED
Phase I5 (remote LAN/ZeroTier) and I6 (real OpenCode) from the earlier phase; Phase J: 192K/256K stress, PPL > 8192, MTP at > 128K, cold-start time, multi-client load, MTP N ≥ 7, power-capped runs (not allowed by constraints), NCCL (not compiled; no rebuild per constraints).

## 6. Decision needed
Switch production (`scripts/start_inference.sh agent` reads `configs/optimal_config.json`) to `agent_3gpu`? If yes, I will back up the current file, promote the 3-GPU profiles into `optimal_config.json` (keeping the 2-GPU/single profiles as fallbacks), restart on 8090 with key + canary, and update `opencode_config.json` if needed. **No change has been made.**
