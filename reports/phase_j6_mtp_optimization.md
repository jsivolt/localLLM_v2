# Phase J6 — MTP Optimization on 3 × RTX 3060

Host AI-06 · Qwen4-35B-A3B UD-Q4_K_M · llama.cpp 22089e2b (unchanged) · 3-GPU layer split, `-ngl auto -fitt 64`, 128K context, `-ctk/-ctv q4_0`, `-t 6 -b 2048 -ub 512`, `--cache-ram 8192`, thinking OFF unless stated.
Raw rows: `results/phase_j/mtp_benchmark.csv` (phase `J6`, `J6b` follow-up), driver `tools/phase_j6.py`, `phase_j6b.py`, `phase_j6c.py`. Every row is correctness-gated (code executed against unit tests, needle/tool answers verified).

## 1. Workloads
| Workload | Method | Correctness gate |
|---|---|---|
| code_gen | 3 tasks (TTL-LRU, expression parser, intervals), ~100-token prompt, 500–1000-token output, temp 0.2, 3 reps | generated Python executed against unit tests |
| code_think | same tasks, thinking enabled (14K budget) | unit tests; non-terminating thinking = fail |
| long_prompt_32k | ~90 % of 32K, needle at 10/50/90 %, short answer | needle + 20-number sequence |
| long_prompt_128k | ~90 % of 128K, needle at 50 % (1 rep) | needle + sequence |
| tool_call | 3-turn read_file → write_file bug-fix exchange | tool arguments checked |
| multiturn_cache | 4 turns over a 20K-token document, prompt cache on | needle every turn |
| tg_seq | integer sequences — **flagged: trivially predictable, inflates acceptance; not used for any decision** | – |

N = 0 (OFF), 1, 2, 3, 4, **5, 6 (both supported by this build and loaded fully GPU-resident)**.

## 2. Residency / VRAM with MTP (128K, q4_0, `-ub 512`)
| N | Non-PLE experts on host | free after load (GPU0/1/2, MiB) | VRAM in use (GPU0/1/2, MiB) |
|---|---|---|---|
| OFF | 0 | 3302 / 4105 / 3422 | 8641 / 7836 / 8521 |
| 1–6 | 0 | 3302–3306 / 4107–4111 / **2104–2108** | 8645 / 7838 / 9871 |

MTP weights (+566 MiB) land on CUDA2. The draft length does not change VRAM. All 3-GPU MTP configurations keep every non-PLE weight on GPU.

## 3. Results (means of valid rows; acceptance = Σaccepted/Σdrafted)
| Workload | OFF | N=1 | N=2 | N=3 | N=4 | N=5 | N=6 |
|---|---|---|---|---|---|---|---|
| code_gen TG tok/s | 66.2 | 86.3 | 97.8 | 102.6 | 104.8 | 103.4 | 99.6 |
| code_gen acceptance | – | 94.3 % | 88.8 % | 81.4 % | 76.9 % | 70.6 % | 64.4 % |
| code_gen e2e s | 12.2 | 10.7 | 8.9 | 8.4 | 7.4 | 8.1 | 8.6 |
| code_think TG | 64.7 | 82.6 | 91.6 | 95.9 | 97.7 | 96.3 | 97.3 |
| tool_call TG | 66.8 | 85.8 | 98.3 | 100.0 | 104.6 | 105.1 | 102.1 |
| tool_call acceptance | – | 94.1 % | 90.1 % | 79.1 % | 77.6 % | 73.8 % | 67.1 % |
| long_prompt_32k TG | 61.3 | 79.3 | 94.5 | 102.6 | 109.7 | 115.0 | 120.8 |
| long_prompt_32k PP | 3032 | 2313 | 2306 | 2304 | 2305 | 2308 | 2306 |
| long_prompt_128k TG (1 rep) | 56.4 | 71.6 | 85.6 | 91.0 | 103.2 | 106.1 | 110.9 |
| long_prompt_128k TTFT s | 40.7 | 55.9 | 56.0 | 56.0 | 55.9 | 55.9 | 56.0 |
| multiturn_cache TG (15-token answers, noisy) | 60.8 | 70.8 | 80.5 | 82.0 | 73.3 | 89.2 | 78.5 |
| multiturn_cache acceptance | – | 84.4 % | 78.3 % | 61.7 % | 46.2 % | 57.3 % | 38.2 % |
| tg_seq (flagged, not used) | 66.4 | 89.1 | 104.6 | 117.1 | 126.8 | 133.9 | 139.6 |

* long-prompt TG rows come from an ~80-token answer that is partly a number sequence, so they over-state acceptance (95–100 %) — real code/tool rows are the decision basis.
* `-ub 2048` reference (MTP OFF): PP 3505 (32K) / 3769 (128K), TTFT 8.3 s / 31.5 s, TG unchanged (66.3 code, 61.5 long, 56.4 @128K). MTP cannot use `-ub 2048` safely at 128K (J5: layers rebalance, PP 1631, 1.4 GiB headroom).
* Draft-token TG gains plateau at **N = 3–4 on real code/tool work** (+55 % / +58 % over OFF); N = 5–6 add nothing and acceptance keeps dropping.
* Compared to Phase I (2 GPU, MTP-3, 128K): TG 82.0 → **91.0** (long) and 128K prefill 915 → **2117**.

## 4. Correctness at temperature 0.2 — MTP effect NOT established
`lru_ttl` and `intervals` pass 100 % in every configuration. `expr_eval` (recursive-descent parser) is a **flaky task** that separates samples: it was first read as an MTP effect (J6: OFF 11/12 vs N=2..4 much lower), so a controlled follow-up was run (J6d: 12 reps per configuration, one variable at a time, plus the J8 stress rows).

| Configuration (128K, `-ub`, KV) | expr_eval pass |
|---|---|
| OFF, ub 512, q4_0 (J6/J6b) | 9/9 |
| OFF, ub 2048, q4_0 (J6) | 2/3 |
| **J6d** OFF, ub 512, f16 | 6/12 |
| **J6d** OFF, ub 2048, f16 | 5/12 |
| **J6d** OFF, ub 2048, q4_0 | 7/12 |
| **J6d** OFF, ub 512, q4_0 | 8/12 |
| J8 stress, OFF, ub 2048, f16 (after long-context traffic) | 1/4 |
| **All MTP OFF** | **38/64 (59 %)** |
| N=1 | 7/9 (78 %) |
| N=2 (J6, J6b, J6d f16, J8 stress) | 18/37 (49 %) |
| N=3 (J6, J6b, J8 speed profile at 16K) | 8/14 (57 %) |
| N=4 | 2/9 (22 %) |
| N=5 / N=6 | 1/3 / 1/3 |

* MTP OFF itself only passes ≈ 59 % on this task, so the early OFF result (11/12) was a favourable sample. Fisher exact vs OFF: N=1 p=0.47, N=2 p=0.31, N=3 p=1.0, N=4 p=0.07, N=5/6 p=0.57. **No significant correctness penalty from MTP N ≤ 3 is demonstrated**; N=4 is a weak signal (9 samples) and N=5/6 are untested at useful sample sizes.
* Neither `-ub` (512 vs 2048) nor KV type (f16 vs q4_0) changes the pass rate beyond noise.
* **Greedy (temperature 0) check (`phase_j6c.py`):** MTP-3 vs OFF on the three tasks, 2 repeats each: all 6 generations pass; outputs are **not bit-identical** (first divergence at character 77–216, floating-point differences in batched verification) but each configuration is deterministic run to run.
* Failed `expr_eval` outputs are real model errors in the generated parser (tracebacks in `logs/f_fail_*.txt`), not server faults.
* code_think (3 samples per N): OFF 3/3, N1 3/3, N2 3/3, N3 2/3, N4 2/3, N5 3/3, N6 2/3 (failures = thinking that did not terminate within 14K tokens) — too small to rank configurations.
* Practical consequence: because a single-shot hard-code success rate is ≈ 50–60 % regardless of MTP, agent quality depends on tool feedback loops (Phase I6, NOT TESTED), not on this metric.

## 5. MTP break-even
Cost of MTP: slower prefill (PP ≈ 2300 at 32K / 2120 at 128K vs 3032–3505 / 2914–3769 with MTP OFF). Benefit: per-generated-token time saved = 1/TG_off − 1/TG_N (TG_off = 66.3 on code_gen).

| N | saved per token | break-even output tokens, cold 32K prompt (+4.2 s TTFT vs OFF `-ub 2048`) | break-even, cold 128K prompt (+24.5 s) |
|---|---|---|---|
| 1 | 3.50 ms | 1200 | 7000 |
| 2 | 4.86 ms | 865 | 5040 |
| 3 | 5.34 ms | 790 | 4590 |
| 4 | 5.54 ms | 760 | 4420 |
| 5 | 5.41 ms | 780 | 4530 |
| 6 | 5.04 ms | 830 | 4860 |

* Short prompts (≤ a few K tokens, or any prompt-cache hit): TTFT 0.36 s vs 0.32 s — **break-even is immediate**, MTP always wins.
* Cold long prompts followed by short answers (< ~800 tokens at 32K, < ~4.5K tokens at 128K): MTP OFF finishes sooner.
* Agent loops are dominated by cached prefixes + small increments, so MTP wins for agent use; the first cold fill of a 128K context is faster with MTP OFF (31.5 s vs 56 s).

## 6. Decisions
1. **N=3 is no longer the best agent choice.** On real code/tool work N=2 delivers 95 % of N=3's TG (97.8 vs 102.6 code, 98.3 vs 100.0 tool) at higher acceptance (89 % vs 81 %). N=4 is +2 % TG over N=3 with falling acceptance (77 %) and the only weak correctness signal; N=5–6 add nothing.
2. **agent_3gpu: MTP N=2, `-ub 512`, f16 KV** (97.8–98.3 TG on code/tool, 106 TG short answers, e2e 8.9 s vs 12.2 s for code_gen). Break-even is immediate for cached/short prompts.
3. **speed_3gpu: MTP N=3 at 16K** (plateau of real-work TG; N=4 not worth the extra risk).
4. **long_context_3gpu: MTP OFF with `-ub 2048`** — fastest cold 128K prefill (PP 3769–3824, TTFT 31 s vs 56 s with MTP) and the fallback if MTP is ever suspected of harming a workload.
5. MTP-vs-OFF task-completion quality in a real agent loop remains to be verified in Phase I6 (NOT TESTED).

## 7. Not tested
* MTP on 1–2 GPUs in Phase J (Phase F/I data only).
* N ≥ 7.
* Multi-turn quality with tool-call chains > 3 turns at each N (only the 3-turn exchange above).
