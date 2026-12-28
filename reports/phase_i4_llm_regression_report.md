# Phase I4 — LLM Performance Regression (after the quad-channel memory fix)

Host AI-06, DIMMs in A1/B1/C1/D1 (quad-channel, 2133 MT/s, STREAM Triad 44 GB/s; before: 22 GB/s). Same model (Qwen4-35B-A3B UD-Q4_K_M), same llama.cpp commit `22089e2b…`, same driver/CUDA, same harness (`tools/bench.py`), same corpus text and needle protocol as Phase G/H/F. The service on 8090 was stopped for the runs (GPU exclusive) and restored afterwards (`agent`, canary PASS).

* Data: `results/phase_i/llm_regression.csv` (261 rows: phase `I4` = profile regression 168, `I4F` = Phase-F protocol 27, `I4T` = retune 66). **All 261 rows passed their correctness check (needle code + 1..N sequence, executed unit tests, structured tool call + fix).** Historical `results/benchmark_results.csv` untouched; "before" below is read from it.
* Tools: `tools/phase_i4.py`, `tools/phase_i4b.py`, `tools/phase_i4_analyze.py`.
* Method: window filled ≥ 90 % with real text; needle at 10/50/90 %, 3 repetitions each (9 needle runs + 3 TG runs per context); metrics sampled during each request (VRAM max, GPU/CPU util, host RSS of llama-server, PCIe RX max). PP = prompt tokens / prefill time, TTFT = first streamed token (prefill-dominated). Before values are means of the original valid rows with the same test/context.

## 1. Profile regression (profiles as deployed in `optimal_config.json`)

Columns: PP and TG are means ± SD over the 9 needle runs (long prompt); "TG short" = 200-number generation, 3 runs. Δ = after vs before. VRAM = max MiB per GPU; RSS = llama-server host RSS (GiB); CPU % = system CPU during the request; PCIe = max RX MB/s.

| Profile | Ctx | Valid | PP after | PP before | Δ | TG after | TG before | Δ | TG short after | before | Δ | TTFT s after | before | e2e s | VRAM | RSS | CPU % | PCIe RX | MTP accept |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| single_gpu | 16K | 12/12 | 1078 ± 8 | 835¹ | +29 % | 37.9 ± 0.2 | 33.6¹ | +13 % | 39.0 | 34.5¹ | +13 % | 14.0 | 16.7¹ | 16.1 | 11833/32 | 16.2 | 9 | 8296 | – |
| single_gpu | 32K | 12/12 | 1183 ± 5 | 1144 | +3 % | 37.0 ± 0.1 | 32.2 | **+15 %** | 39.0 | 34.4 | **+13 %** | 25.2 | 25.0 | 27.4 | 11869/32 | 17.6 | 8 | 8360 | – |
| speed | 16K | 12/12 | 1730 ± 7 | 1483² | +17 % | 100.7 ± 1.9 | 99.0² | +2 % | 107.6 | – | – | 8.9 | – | 9.7 | 11713/11544 | 5.3 | 8 | 4095 | 97 % |
| long_context | 128K | 12/12 | 1561 ± 5 | 1547 | +1 % | 53.6 ± 0.1 | 52.6 | +2 % | 63.8 | 62.4 | +2 % | 76.1 | 76.4 | 77.6 | 11785/11732 | 11.8 | 6 | 7527 | – |
| long_context | 64K | 12/12 | 1661 ± 6 | 2513³ | –³ | 56.2 | 58.9³ | –³ | 63.7 | 66.8³ | –³ | 36.2 | 23.8³ | 37.7 | 11775/11722 | 9.0 | 7 | 4887 | – |
| long_context | 32K | 12/12 | 1719 ± 1 | 2542³ | –³ | 58.0 | 60.9³ | –³ | 63.6 | 66.9³ | –³ | 17.3 | 11.7³ | 18.7 | 11774/11721 | 6.3 | 7 | 3787 | – |
| long_context | 16K | 12/12 | 1719 ± 3 | 2559³ | –³ | 60.3 | 63.8³ | –³ | 63.8 | 67.5³ | –³ | 8.8 | 5.8³ | 10.1 | 11773/11719 | 4.4 | 9 | 4980 | – |
| agent (MTP-3) | 128K | 12/12 | 915 ± 1 | 878 | +4 % | 82.0 ± 1.4 | 78.3 | +5 % | 101.3 | 96.0 | +5 % | 129.6 | 134.6 | 130.6 | 11833/11608 | 12.5 | 7 | 8540 | 97 % |
| agent (MTP-3) | 64K | 12/12 | 960 ± 1 | – | – | 87.2 ± 1.2 | – | – | 101.2 | – | – | 62.6 | – | 63.5 | 11827/11596 | 11.5 | 7 | 8362 | 97 % |
| agent (MTP-3) | 32K | 12/12 | 981 ± 1 | – | – | 89.5 ± 1.7 | – | – | 101.2 | – | – | 30.3 | – | 31.2 | 11827/11596 | 8.3 | 7 | 8348 | 97 % |
| agent (MTP-3) | 16K | 12/12 | 981 ± 1 | – | – | 92.9 ± 1.3 | – | – | 101.4 | – | – | 15.3 | – | 16.2 | 11827/11596 | 5.9 | 8 | 8258 | 97 % |

¹ Original 16K single-GPU row is Phase C (`-ub 2048 -b 2048 -c 16384`), not the deployed recipe, so the 16K Δ is not like-for-like. The 32K row (Phase H, identical args) is the valid comparison.
² Phase F `mtp3_c16k` (same args as the speed profile). The Phase-F protocol re-run (§3) is the like-for-like check. The one outlier is the prefill gain (+17–18 %), see §3.
³ Not like-for-like: the original Phase G servers were sized per context (`-c` = 16K/32K/64K) and the profile server is `-c 131072`, so the large q4_0 KV reservation leaves less VRAM for weights at short prompts. Like-for-like per-context servers are in §2.
agent 16K–64K and speed: no original rows with this test shape (NOT AVAILABLE).

Needle retrieval: **every profile × context × position = 3/3** (14 profile/context groups × 9 = 126 needle runs, plus 42 short-TG runs; all correct).

## 2. Like-for-like per-context servers (long_context args, `-c` = tested context, q4_0 KV, `-ub 1024`)

| Ctx | Valid | PP after | PP before | Δ | TG after | TG before | Δ | TG short after | before | TTFT s after | before | VRAM | RSS | PCIe RX |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 16K | 12/12 | 2582 ± 21 | 2559 | +1 % | 64.2 | 63.8 | +1 % | 68.0 | 67.5 | 5.8 | 5.8 | 11783/11198 | 2.5 | 774 |
| 32K | 12/12 | 2563 ± 10 | 2542 | +1 % | 61.5 | 60.9 | +1 % | 67.5 | 66.9 | 11.6 | 11.7 | 11825/11076 | 3.0 | 2021 |
| 64K | 12/12 | 2523 ± 6 | 2513 | +0 % | 59.3 | 58.9 | +1 % | 67.5 | 66.8 | 23.7 | 23.8 | 11835/11530 | 3.3 | 2687 |
| 128K (profile) | 12/12 | 1561 ± 5 | 1547 | +1 % | 53.6 | 52.6 | +2 % | 63.8 | 62.4 | 76.1 | 76.4 | 11785/11732 | 11.8 | 7527 |

Dual-GPU long-context performance is **unchanged within ≈ 1–2 %** by the 2× host bandwidth (the run-to-run SD is ≈ 0.2–0.5 %, so +1–2 % is at the noise/edge level).

## 3. Phase-F protocol (MTP, code generation, tool calling), same configs as the original Phase F

| Config | Test | Valid | PP after | PP before | Δ | TG after | TG before | Δ | TTFT s | e2e s | Draft accept after | before |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| mtp_off (32K) | long_prompt | 3/3 | 2562 | 2555 | 0 % | 62.3 ± 0.1 | 62.0 | 0 % | 11.19 | 12.5 | – | – |
| mtp_off | code_gen (executed tests) | 3/3 | – | – | – | 67.2 ± 0.3 | 66.9 | 0 % | 0.27 | 12.5 | – | – |
| mtp_off | tool_call | 3/3 | – | – | – | 67.7 ± 0.3 | 67.3 | +1 % | 1.18 | 4.1 | – | – |
| mtp3 `-ub 512` (agent, 32K) | long_prompt | 3/3 | 1512 | 1493 | +1 % | 96.8 ± 1.1 | 93.8 | +3 % | 18.94 | 19.8 | 97 % | 95 % |
| mtp3 `-ub 512` | code_gen | 3/3 | – | – | – | 92.9 ± 0.9 | 92.0 | +1 % | 0.35 | 9.8 | 79 % | 81 % |
| mtp3 `-ub 512` | tool_call | 3/3 | – | – | – | 95.6 ± 0.6 | 92.8 | +3 % | 0.97 | 3.2 | 82 % | 82 % |
| mtp3 `-c 16384` (speed) | long_prompt | 3/3 | 1745 | 1483 | +18 % | 101.1 ± 1.1 | 99.0 | +2 % | 8.01 | 8.8 | 97 % | 97 % |
| mtp3 `-c 16384` | code_gen | 3/3 | – | – | – | 95.4 ± 1.3 | 93.0 | +3 % | 0.34 | 9.1 | 83 % | 83 % |
| mtp3 `-c 16384` | tool_call | 3/3 | – | – | – | 95.4 ± 0.2 | 92.8 | +3 % | 0.97 | 3.2 | 82 % | 82 % |

MTP-3 speed-up over MTP-off (code/tool calling, 32K): 92.9/67.2 = ×1.38 and 95.6/67.7 = ×1.41 now, versus ×1.38 and ×1.38 before. Draft acceptance is unchanged. The one outlier, `mtp3_c16k` long-prompt PP +18 % (the same figure appears in the main speed run: 1730 vs 1483), is not explained by memory bandwidth (the same 16K PP for `mtp_off`/`ub512` configs moved 0–1 %); I did not isolate its cause (NOT TESTED; possibly the original row was measured under a different thermal/clock state).

## 4. Retune of CPU threads and micro-batch (needle@50 ×3 + TG ×3 each, all valid 6/6)

Single GPU, 32K, `-b 4096`, MTP off (this is the expert-offload case, most dependent on host RAM and CPU):

| Config | PP | TG long | TG short | RSS | CPU % |
|---|---:|---:|---:|---:|---:|
| `-t 6  -ub 4096` (current) | 1184 ± 3 | 36.4 ± 0.5 | 38.9 | 14.8 | 8 |
| `-t 10 -ub 4096` | 1186 | 39.3 ± 0.8 | 41.1 | 14.8 | 9 |
| `-t 12 -ub 4096` | 1186 | 38.9 ± 0.1 | 41.3 | 14.8 | 10 |
| **`-t 16 -ub 4096`** | 1186 | **39.8 ± 0.5** | **41.8** | 14.8 | 12 |
| `-t 20 -ub 4096` (all SMT) | 1186 | 37.1 ± 1.2 | 40.7 | 14.8 | 13 |
| `-t 6  -ub 2048` | 852 | 37.7 | 39.8 | 14.0 | 7 |
| `-t 10 -ub 2048` | 854 | 38.9 ± 2.2 | 42.8 | 14.0 | 8 |

Dual GPU `long_context`, 128K, q4_0 KV:

| Config | PP | TG long | TG short | TTFT s | VRAM |
|---|---:|---:|---:|---:|---|
| `-t 6 -ub 1024` (current) | 1561 | 53.7 | 63.8 | 75.8 | 11783/11728 |
| `-t 10 -ub 1024` | 1564 | 54.0 | 64.4 | 75.6 | same |
| `-t 6 -ub 2048` | 1652 | 52.4 | 62.0 | 71.6 | 11893/11830 |
| `-t 6 -ub 512` | 1427 | 55.3 | 65.9 | 82.9 | 11813/11886 |

(The `-ub` trade-off — larger ub = faster PP, slower TG — is the same as in Phase E/G; no new optimum.)

## 5. Analysis

1. **Single-GPU expert offloading.** Bandwidth doubled; TG improved **+13–15 %** (32.2 → 37.0 long, 34.4 → 39.0 short at `-t 6`), PP +3 % at 32K (PP stays ≈ 1180 because it is bounded by GPU compute/PCIe: PCIe RX ≈ 8.3 GB/s, unchanged). TG did not scale with bandwidth (×2.0 → +13–15 %), so the host-expert path is not purely DRAM-bound any more. **Threads now matter** (before: no effect, < 0.5 %; now `-t 16` gives +9 % TG over `-t 6`, SMT-saturated `-t 20` is worse). Total vs the pre-Phase-I recipe: TG 32.2 → 39.8 (**+24 %**), short 34.4 → 41.8 (+22 %). Interpretation (inferred, not profiled with counters): once the memory ceiling is lifted, the CPU's expert matmul compute and thread count become the limiter.
2. **Dual GPU, 128K.** PP/TG **+1–2 %** (inside noise); per-context 16–64K servers +0–1 %. Host RSS is only 4–12 GiB and VRAM is full, so almost no expert compute runs from host RAM; the doubled bandwidth has almost nothing to accelerate. Higher host-RAM speed (2666) is therefore not expected to help the dual-GPU profiles.
3. **MTP.** Gains +1–5 % TG (agent 128K 78.3 → 82.0; speed 99 → 101), speed-up ratio over MTP-off ×1.38–1.41 vs ×1.38 before, draft acceptance 97 % (long prompt) / 79–83 % (code) / 82 % (tool calls), identical to before. Memory bandwidth does not change MTP economics; MTP-3 stays the best choice for `agent`/`speed`; its prefill penalty (agent 128K PP 915 vs long_context 1561) is unchanged.
4. **Threads / micro-batch retune.** Dual GPU: no change (`-t 6`, current `-ub` stay optimal). Single GPU: `-t 16` beats `-t 6` (+9 % TG, PP unchanged); `-ub 4096` remains best for PP.
5. **Correctness.** 261/261 rows valid; needles 3/3 at 10/50/90 % for all profiles up to 128K; code/tool tests pass; MTP outputs correct.

## 6. Config change (only where a measurable, correctness-gated gain exists)

* `configs/optimal_config.json` → **`single_gpu`: `-t 6` → `-t 16`** (TG +9 % at equal PP, 3 reps, SD ≤ 0.8). Previous file saved as `configs/optimal_config.pre_phase_i.json`; the pre-Phase-I measured numbers are kept in the config and a `phase_i_update` note added. Startup canary of the changed profile: PASS (auth, arithmetic, tool call, context recall). Then the service was returned to the `agent` profile.
* `agent`, `speed`, `long_context`: **unchanged** (no measurable gain from memory/threads/ub).

## 7. Limits / NOT TESTED

* Host system RAM usage is the llama-server RSS (mmap-resident pages), not total `free`; page-cache size not tracked.
* GPU-side counters per request beyond VRAM/PCIe were not separated by direction beyond RX max.
* DDR4-2666 setting not tested (BIOS change = user action).
* agent 16K–64K and speed have no original like-for-like rows (NOT AVAILABLE); speed/agent are validated through the Phase-F-protocol rows instead.
* Single-GPU TG limiter (CPU compute vs PCIe vs memory latency) not profiled with perf counters.
