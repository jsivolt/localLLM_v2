# Phase G — Context Window Optimization

Host AI-06 (i9-9820X, 2× RTX 3060 12 GB), llama.cpp `22089e2` (build 13494), Qwen4-35B-A3B UD-Q4_K_M.
Base config for every row: `--device CUDA0,CUDA1 --split-mode layer -ngl auto -fitt 64 -t 6 -b 2048 -ub 1024 --load-mode none -fa on -np 1 --jinja`.
Raw data: `results/benchmark_results.csv` (phase `G` = needle matrix, `G2` = cache/session/overflow), `results/ppl.csv` (rows `G,kv_*`).
Harness: `tools/phase_g.py`, `phase_g_chain.sh`, `phase_g_ppl.py`, `phase_g2.py`, `phase_g3.py`.

## 1. Method

* Context windows 16K / 32K / 64K / 128K (16384 … 131072), KV cache f16 / q8_0 / q4_0 (K and V both), Flash Attention on.
* Prompt = real text (llama.cpp docs and source, deterministic shuffle) sized so that the **prompt alone fills ≥ 90 %** of the window (measured fill: 90.2 – 91.0 %).
* One "catalog reference tag" needle inserted at 10 %, 50 %, 90 % of the text. A request is **correct** only if the exact tag is returned *and* the follow-up integer sequence is intact. Failing rows would be kept in the CSV with `valid=0`; none failed in this phase.
* Screening: 1 run × 3 positions × 12 (ctx × KV) cells. Final candidates: 3 repetitions × 3 positions (9 needle runs, plus the screen run → 12).
* All numbers come from the server's own `timings` (PP = prompt tok/s, TG = generated tok/s) and wall-clock TTFT/E2E.

## 2. Context × KV matrix (needle retrieval)

Means over valid runs (± population SD). 92 of 92 needle runs in this phase were retrieved correctly, at every position.

| config | valid/total | PP tok/s | TG tok/s | TTFT s | E2E s | VRAM0/1 MiB | RSS GiB | draft acc |
|---|---|---|---|---|---|---|---|---|
| 16K_f16 | 12/12 | 2551±29 | 64.5±0.1 | 5.8 | 7.1 | 11649/11416 | 5.7 | |
| 16K_q8_0 | 3/3 | 2552±37 | 64.0±0.1 | 5.8 | 7.1 | 11833/11304 | 5.5 | |
| 16K_q4_0 | 3/3 | 2559±33 | 63.8±0.0 | 5.8 | 7.1 | 11783/11254 | 5.5 | |
| 32K_f16 | 12/12 | 2556±18 | 62.0±0.1 | 11.6 | 12.9 | 11709/11772 | 8.2 | |
| 32K_q8_0 | 3/3 | 2528±23 | 61.1±0.1 | 11.7 | 13.1 | 11703/11454 | 8.0 | |
| 32K_q4_0 | 3/3 | 2542±26 | 60.9±0.1 | 11.7 | 13.0 | 11825/11132 | 8.0 | |
| 64K_f16 | 3/3 | 1662±4 | 56.2±0.1 | 35.9 | 37.4 | 11785/11784 | 10.7 | |
| 64K_q8_0 | 3/3 | 1725±4 | 57.3±0.1 | 34.6 | 36.0 | 11887/11724 | 10.2 | |
| **64K_q4_0** | 12/12 | **2513±10** | **58.9±0.2** | **23.8** | 25.1 | 11835/11586 | 10.1 | |
| 128K_f16 | 3/3 | 1190±1 | 48.3±0.1 | 99.4 | 101.1 | 11895/11800 | 14.2 | |
| 128K_q8_0 | 12/12 | 1352±1 | 50.0±0.1 | 87.5 | 89.1 | 11895/11736 | 13.3 | |
| **128K_q4_0** | 12/12 | **1547±2** | **52.6±0.1** | **76.4** | 78.0 | 11783/11784 | 12.6 | |
| 128K_q4_0 + MTP-3 (`-ub 512`) | 9/9 | 878±1 | **78.3±0.7** | 134.6 | 135.7 | 11833/11488 | 13.6 | 97 % |
| 128K_q8_0 + MTP-3 (`-ub 512`) | 2/2 (run stopped early: clearly slower) | 757±1 | 74.7±0.1 | 156.2 | 157.3 | 11865/11490 | 14.2 | 97 % |

Short-prompt generation (`tg_short`, 41-token prompt, 200 numbers): 16K 67.5, 32K 67.2, 64K q4_0 66.8 (f16 62.9), 128K q4_0 62.4 (q8_0 58.3, f16 55.7); with MTP-3 at 128K q4_0: **96.1 tok/s** (draft acceptance ≈ 100 %).

### Observations

1. **Quantized KV is a speed win here, not just a memory saving.** The two 12 GB cards cannot hold the whole backbone, so at larger contexts f16 KV pushes more expert weights to the host. At 64K, q4_0 gives PP 2513 vs 1662 (+51 %); at 128K PP 1547 vs 1190 (+30 %) and TG +9 %. At ≤ 32K the KV is small and the type makes no meaningful difference (≤ 1.5 % TG).
2. Retrieval was correct in every run, including q4_0 at 128K, at 10 / 50 / 90 % positions.
3. VRAM stays at 11.1 – 11.9 GiB per card at every setting (the `-fitt 64` margin); no OOM at any context.
4. Host RSS grows with context (5.5 → 14 GiB) as offloaded expert weights are paged in; 62 GiB RAM leaves ample margin.
5. MTP at long context: TG +49 % (52.6 → 78.3) but PP −43 % (1547 → 878), consistent with the MTP prefill penalty found in Phase F. A *cold* 118K prompt takes 135 s instead of 76 s; MTP pays off when the prefix is cached (§4) or when output is substantial.

## 3. KV quantization quality (perplexity, wikitext-2, dual GPU)

| KV type | PPL @ 2048 ctx (16 chunks) | PPL @ 8192 ctx (6 chunks) |
|---|---|---|
| f16 | 6.5445 ± 0.1318 | 6.0292 ± 0.0961 |
| q8_0 | 6.5588 ± 0.1323 (+0.22 %) | 6.0351 ± 0.0961 (+0.10 %) |
| q4_0 | 6.5722 ± 0.1326 (+0.42 %) | 6.0339 ± 0.0959 (+0.08 %) |

Differences are far inside the statistical error; the hybrid attention keeps the KV small. Caveat: wikitext PPL and a needle test do not cover every agentic failure mode. Recommendation: **q4_0 KV for ≥ 64K, f16 for ≤ 32K** (free there).

## 4. Prompt-cache reuse, long session, overflow (128K, q4_0 KV, MTP-3, `-ub 512`, `--cache-ram 8192`, `cache_prompt: true`)

Source: `logs/phase_g2_agent.log`.

**Cache reuse** (52.7K-token document prefix, three different final questions):

| turn | new prompt tokens | cached tokens | TTFT | needle correct |
|---|---|---|---|---|
| 0 (cold) | 52 689 | 0 | 57.6 s | yes |
| 1 | 39 | 52 656 | **0.34 s** | yes |
| 2 | 30 | 52 656 | **0.27 s** | yes |

**Long multi-turn session** (11 user turns of ~10K tokens, full history re-sent each turn, growing to 115.6K tokens = 88 % of the window): every turn re-used the whole previous prefix (`cache_n` = previous total) and processed only the new ~10K tokens (TTFT 10–14 s per turn ≈ 900 tok/s with MTP). The first-turn needle was recalled correctly at turns 3 (40.9K tokens), 7 (85.5K) and 10 (115.7K) with TTFT 0.3 s. VRAM before/after: 11829/11478 → 11835/11490 MiB (stable). Host RSS reached ~18 GiB by the end of all tests (prompt-cache RAM is capped by `--cache-ram 8192`).

**Context overflow handling** (server healthy afterwards in every case):

| case | result |
|---|---|
| prompt 151 302 tokens > 131 072 window | clean `HTTP 400 exceed_context_size_error` (body carries `n_prompt_tokens`, `n_ctx`); no crash, no silent truncation |
| prompt 130 635 tokens (≈ full window) + long-generation request | completed normally (model ended its answer after 108 tokens) |
| generation running into the window end (16K ctx, 15.7K prompt, 4000 tokens requested) | stopped at `n_tokens = 16383`, `finish_reason = "length"`, 676 tokens; no context shift, no corruption |
| request after the overflow tests | correct (sequence test OK, TG 96.5 tok/s with MTP, `/health` = 200) |

The server never shifts context, so the client (OpenCode) must compact **before** the window fills; hence the 15 % compaction buffer in the OpenCode config.

## 5. Candidate selection

| role | context | KV | MTP | reason |
|---|---|---|---|---|
| speed | 16K | f16 | N=3, `-ub 1024` (Phase F: TG 93–101, PP 1483) | fastest decode; f16 is free at small ctx |
| long_context | 128K | q4_0 | off, `-ub 1024` | best cold 128K prefill (PP 1547, TTFT 76 s) |
| agent | 128K | q4_0 | N=3, `-ub 512`, `--cache-ram 8192` | OpenCode re-sends a growing prefix → only deltas are prefilled; decode +49–55 % |
| single_gpu | 32K | f16 | off | fallback (validated in Phase H) |

Rejected: f16 / q8_0 KV at 128K (slower, no measurable quality gain), q8_0 + MTP at 128K (slowest), `-ub 2048` (Phase E).

## 6. NOT TESTED / limits

* 128K with `-ub 2048` / `4096` (Phase E: ub 2048 spills more weights, ub 4096 OOMs at 32K).
* Context beyond the 128K window / rope scaling.
* Multi-slot (`-np > 1`) concurrency — all profiles use one slot.
* Prompt-cache reuse with MTP *off* was not run separately (the cache logic is independent of MTP; exercised with MTP on).
* 16K/32K/64K with MTP at the exact needle-fill: Phase F covers 16K and 32K MTP workloads; 64K + MTP not measured.
