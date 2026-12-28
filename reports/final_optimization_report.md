# Final Optimization Report — Qwen4-35B-A3B Q4_K_M on AI-06 (i9-9820X + 2× RTX 3060 12 GB)

Model: Qwen4-35B-A3B UD-Q4_K_M (only model/quant used). llama.cpp `22089e2be17c78565b3a63f3d3a2285ff008f83e` (build 13494), CUDA 13.0 user-space toolkit (driver 595.112.07), `GGML_CUDA=ON GGML_NATIVE=ON CMAKE_CUDA_ARCHITECTURES=86 Release`.
Every figure below comes from `results/benchmark_results.csv` / `results/ppl.csv` rows that passed their correctness check (needle retrieval + ordered-sequence check, code tests, tool-call JSON). Rows that failed are kept with `valid=0` and excluded.

## 1. Outcome

* Both GPUs passed the VRAM integrity test with **0 errors** (≈ 98 % of each card covered, multiple buffer sizes and data patterns), so dual-GPU deployment was allowed (Phase A).
* Best configuration: **dual-GPU layer split with tuned fit target and micro-batch** (`-fitt 64 -ub 1024`), **q4_0 KV cache for long contexts**, and **MTP N=3 (`-ub 512`)** for the agent/speed profiles.
* Service deployed on **port 8090**, API-key protected, canary-checked at every start, validated end-to-end with OpenCode.

### Best configuration

| role | config | measured |
|---|---|---|
| **agent** (deployed, default) | 2 GPU layer split, ctx 131072, KV q4_0, `-fitt 64 -b 2048 -ub 512 -t 6 -fa on --load-mode none`, `--spec-type draft-mtp --spec-draft-n-max 3`, `--cache-ram 8192` | decode 96 tok/s short, 78 tok/s after a 118K prompt; cached-prefix TTFT 0.24–0.34 s; 10K new tokens ≈ 10–14 s |
| **speed** | same, ctx 16384, KV f16, `-ub 1024`, MTP-3 | decode **105.5 tok/s**; long prompt PP 1483–1579 |
| **long_context** | 2 GPU, ctx 131072, KV q4_0, `-ub 1024`, MTP off | 118K needle: PP 1547, TG 52.6, TTFT 76 s |
| **single_gpu** | CUDA0 only, ctx 32768, `-b 4096 -ub 4096`, MTP off | PP 1144, TG 32.2 (34.4 short) |

`configs/optimal_config.json` holds the exact argument lists; `configs/opencode_config.json` the OpenCode setup (ctx 131072, output 16384, 15 % compaction reserve, thinking on, no `reasoning_effort: medium`, which the chat template rejects).

## 2. Performance vs the old server (Xeon w3-2423 + 1× RTX A2000)

Old stable figures from the task; new figures are measured prompts filling ≥ 90 % of the window (Phase G), mean of repeated valid runs. MTP rows use the profile that is actually deployed for that role.

| context | old PP / TG | new PP / TG, MTP off | PP gain | TG gain | new with MTP-3 (PP / TG) | TG gain |
|---|---|---|---|---|---|---|
| 16K | 1199 / 39.8 | **2551 / 64.5** (f16) | **+113 %** (×2.13) | **+62 %** | 1483 / 99.0 | +149 % |
| 32K | 1138 / 38.6 | **2556 / 62.0** (f16) | **+125 %** (×2.25) | **+61 %** | 1493 / 93.8 (`-ub 512`) | +143 % |
| 64K | 1075 / 36.3 | **2513 / 58.9** (q4_0) | **+134 %** (×2.34) | **+62 %** | NOT TESTED | — |
| 128K | 986 / 33.5 | **1547 / 52.6** (q4_0) | **+57 %** | **+57 %** | 878 / 78.3 | +134 % (PP −11 %) |

Caveats: the old fill level and prompt text are not known to be identical to this test (real source/doc text, ≥ 90 % fill, TTFT-based PP); the comparison is indicative. MTP lowers prompt-processing speed by 40–47 % (inherent in this build), so it is *not* used for bulk prefill (`long_context` profile) and is net-positive only when generated tokens are ≳ 1/12 of new prompt tokens (Phase F break-even), which is the normal agent pattern with prompt caching.

Other gains from the tuning path (32K, non-MTP, needle-valid): baseline Phase C dual layer split `-ub 2048` PP 1638 / TG 53.2 → tuned `-fitt 64 -ub 1024` PP 2548 / TG 62.7 (+56 % / +18 %). Single card with the old validated recipe: PP 808 / TG 32.5 at 32K.

## 3. What each phase established

| phase | key result |
|---|---|
| A | Ubuntu 22.04, driver 595.112.07, 2× 12 GiB (11.7 GiB usable), PCIe Gen3 x16 each, no P2P ("chipset not supported"), host RAM ≈ 22 GB/s measured, NVMe 2.0–2.8 GB/s; VRAM test 0 errors on both GPUs |
| B | GGUF downloaded and SHA256-verified; build OK; arch `qwen4exp`, 40 layers + MTP block, 256 experts/8 active; PLE (10.7 GiB) lazily mmapped on host; FA, KV quantization, MTP, Jinja template, tool calling, OpenAI API all verified |
| C | single GPU 0 / 1: PP ≈ 835 / TG ≈ 33; dual layer split PP 1724 / TG 55.8 at 16K (×2 PP, ×1.66 TG); PPL 6.5462 (dual = GPU0), 6.5715 (GPU1) |
| D | layer split wins. Tensor split only fits ≤ 16K with `-ub 256/512` (TG 75–79 but PP 1.3–1.7K); row split unsupported; forced full-GPU placement OOMs. `-fitt 64 -ub 1024` raised 32K PP 1636 → 2545 and TG 52.9 → 62.8 |
| E | threads 4–20: no difference (< 0.5 %) → `-t 6`; best batch `-b 2048 -ub 1024` (PP 2548); `-ub 2048` spills more experts to host (TG −3.6 %, PP −20 %); `-ub 4096` OOM; mmap/mlock/no-host/poll options: no effect |
| F | MTP-3 best (TG ×1.35 code / ×1.32 tool-calling vs off at 32K; draft acceptance 80–100 %), N=4 only +1.1–1.2 % over N=3; −47 % PP; `-ub 512` best with MTP; MTP is lossless (outputs same pass rates as MTP off) |
| G | f16/q8_0/q4_0 × 16K–128K all retrieve needles at 10/50/90 % (92/92 runs correct); q4_0 KV is *faster* at ≥ 64K (more weights fit on GPU) with PPL within noise (+0.08–0.42 %); prompt cache, long session and overflow behaviour verified |
| H | all four profiles started via scripts with canary PASS; auth, health, restart, failure paths, OpenCode tool-call run verified |

## 4. Hardware bottlenecks

1. **12 GB VRAM per card.** The backbone is ≈ 21.5 GiB; with compute buffers and KV the two cards (23.4 GiB) can't hold everything at large `-ub`/context, so some expert tensors (layers 38–39, MTP block) run from host RAM. This drives most tuning outcomes (`-ub 1024`, q4_0 KV).
2. **Host memory bandwidth ≈ 22 GB/s** (equals one DDR4-2666 channel; the i9-9820X should reach 60–85 GB/s with four channels). Anything executed from system RAM is slow, and extra CPU threads can't help (thread count irrelevant). DIMM population could not be inspected without root — a likely single-DIMM/single-channel or mixed configuration. Fixing it is the largest remaining hardware upside, mostly for single-GPU and 128K cases.
3. **No GPU P2P, PCIe Gen3.** Tensor split must stage through host memory and loses prefill speed; layer split is the right mode for this board.
4. **MTP prefill penalty** (−40–47 % PP) halves cold 128K prefill speed with MTP (76 s → 135 s TTFT for a 118K prompt); mitigated by prompt cache for agent use.
5. CPU governor `powersave` was left unchanged (no GPU/CPU tuning allowed by constraints); CPU stayed at 6–25 % utilisation, so it is not the limiter.

## 5. Limitations and open issues

* **NOT TESTED:** NCCL-enabled tensor split (build has no NCCL); row split (unsupported by the backend); `-lzm off`; MTP at 64K; 128K with `-ub ≥ 2048`; contexts beyond 128K (model reports 1 M trained context); multi-slot concurrency; prompt-cache reuse with MTP off; remote-client access over LAN/ZeroTier from another machine; firewall state; boot-time autostart; DIMM population/channel layout.
* PPL on GPU1 is 0.4 % above GPU0/dual (6.5715 vs 6.5462, stderr 0.13) — within noise, not isolated further; VRAM integrity test on GPU1 was clean.
* About 7–8 of 9 coding tests pass and thinking runs occasionally fail to terminate within budget; this is model behaviour and equal with MTP on and off (MTP is lossless). Early needle prompts that used the phrase "vault access code" triggered occasional refusals (3/35); the needle wording was changed to a neutral "catalog reference tag" and affected rows are kept as `valid=0`.
* Server never shifts context: the client must compact before the window fills (OpenCode reserve = 15 %). Overflow gives HTTP 400; generation at the window end stops with `finish_reason: length`.
* API key in clear text over HTTP on a private network; no TLS.
* The installed OpenCode (1.2.16) schema differs from the newest docs; the config targets 1.2.16.

## 6. System changes and rollback

No system-level changes were made: no root operations, no driver/CUDA installation, no BIOS/GPU clock/voltage/power-limit changes, no systemd/firewall changes, `~/.config/opencode` untouched (the single `opencode run` validation left one session record in OpenCode's own local data store; remove with `opencode session delete` if unwanted). All artefacts live in `/home/sihot/localLLM_v2`.
Rollback: `scripts/stop_inference.sh`, then `rm -rf /home/sihot/localLLM_v2` removes everything (CUDA user-space toolkit `tools/cuda-13.0`, `llama.cpp`, `models`, logs, API key).

## 7. Deliverables

| file | status |
|---|---|
| `reports/phase_a_…` through `phase_h_…`, `final_optimization_report.md` | written |
| `results/benchmark_results.csv` (+ `results/ppl.csv`) | phases C–H, invalid rows flagged |
| `configs/optimal_config.json`, `configs/opencode_config.json` | written, validated |
| `scripts/setup_llamacpp.sh`, `start_inference.sh`, `stop_inference.sh`, `health_check.sh` (+ `canary.py`) | written and exercised |
| `tools/*.py` | benchmark harness and phase runners (reproducible) |
