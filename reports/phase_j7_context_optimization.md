# Phase J7 — Context Window and KV-Cache Optimization (3 × RTX 3060)

Host AI-06 · Qwen4-35B-A3B UD-Q4_K_M · llama.cpp 22089e2b (unchanged) · 3-GPU layer split, `-ngl auto -fitt 64 -fa on -t 6 -b 2048`, `--cache-ram 0` for the sweep.
Raw rows: `results/phase_j/context_benchmark.csv` (phase `J7`), `ppl.csv`, `tensor_allocation.csv`, `power_thermal.csv`. Drivers: `tools/phase_j7.py`, `phase_j7_session.py`.
Protocol: real text (wikitext-style corpus + needle template) filling ≥ 90 % of the window (measured fill 0.902–0.904); needle at 10 / 50 / 90 % depth × 3 reps = 9 needle requests per configuration (answer = catalog tag + 20-number sequence, both must be right), plus 3 tg_short and 3 tool-call exchanges per configuration. A row is valid only if its answer is correct.

## 1. KV type × context, MTP OFF (`-ub 1024`)
All 12 configurations: **needle 9/9, tool_call 3/3, 0 invalid rows**, 0 non-PLE experts on host.

| Ctx | KV | PP tok/s | TG long | TG short | TTFT s | GPU VRAM in use (MiB) | Avg power W |
|---|---|---|---|---|---|---|---|
| 16K | f16 | 3265 | 64.8 | 67.0 | 4.6 | 8251 / 7426 / 8163 | 301 |
| | q8_0 | 3219 | 63.7 | 66.4 | 4.6 | 8197 / 7354 / 8109 | 304 |
| | q4_0 | 3221 | 63.4 | 66.3 | 4.6 | 8167 / 7314 / 8079 | 305 |
| 32K | f16 | 3480 | 62.6 | 67.2 | 8.5 | 8406 / 7620 / 8318 | 326 |
| | q8_0 | 3430 | 61.5 | 66.4 | 8.7 | 8305 / 7486 / 8217 | 328 |
| | q4_0 | 3434 | 61.4 | 66.4 | 8.6 | 8245 / 7406 / 8158 | 329 |
| 64K | f16 | 3552 | 60.4 | 66.9 | 16.8 | 8711 / 8006 / 8623 | 353 |
| | q8_0 | 3487 | 59.4 | 66.6 | 17.1 | 8603 / 7826 / 8515 | 351 |
| | q4_0 | 3489 | 59.2 | 66.3 | 17.1 | 8483 / 7666 / 8395 | 351 |
| 128K | f16 | 3465 | 57.3 | 66.8 | 34.2 | 9387 / 8842 / 9299 | 368 |
| | q8_0 | 3387 | 56.4 | 66.5 | 34.9 | 9195 / 8502 / 9107 | 365 |
| | q4_0 | 3393 | 56.5 | 66.4 | 34.9 | 8955 / 8182 / 8867 | 366 |

(sd of PP across the 9 needle rows ≤ 90 at 16K, ≤ 15 at 128K.)

**f16 KV is the fastest at every context (+1.3–2.1 % PP, +1–2 % TG) and the most accurate; q8_0 and q4_0 are indistinguishable in speed.** With three GPUs the KV memory is no longer a constraint: even f16 at 128K leaves 2.5–3.1 GiB free per GPU after load (MTP OFF) and nothing spills to host.

### Free VRAM after load (MiB, GPU0/1/2) at 128K
| Config | KV total | free after load |
|---|---|---|
| f16, MTP off, ub 1024 | 3200 | 2572 / 3115 / 2660 |
| q8_0, MTP off | 1700 | 2762 / 3453 / 2850 |
| q4_0, MTP off | 900 | 3002 / 3773 / 3090 |
| f16, MTP-2, ub 512 | 3520 | 2876 / 3451 / **1676** |
| q8_0, MTP-2 | 2020 | 3066 / 3789 / 1866 |
| q4_0, MTP-2 | 1220 | 3306 / 4109 / 2106 |
| f16, MTP off, **ub 2048** | 3200 | 1984 / 2463 / 2008 |

Minimum headroom with the proposed production candidates is 1.7–2.0 GiB per GPU (CUDA2 with MTP; all GPUs at ub 2048).

## 2. Perplexity vs KV type (wikitext-2, 3-GPU, MTP off)
| KV | ctx 2048 × 16 chunks | ctx 8192 × 6 chunks |
|---|---|---|
| f16 | **6.5445 ± 0.132** | **6.0292 ± 0.096** |
| q8_0 | 6.5588 ± 0.132 | 6.0351 ± 0.096 |
| q4_0 | 6.5722 ± 0.133 | 6.0339 ± 0.096 |

Differences (≤ 0.4 %) are well inside the standard error; there is no measurable quality loss from KV quantisation on this test. (PPL at 32K–128K windows: NOT TESTED — only the Phase G protocol sizes 2048 and 8192 were run.)

## 3. 128K with MTP-2 (`-ub 512`) — the agent configuration
| KV | PP | TG long | TG short | TTFT s | draft acceptance | needle | tool | free after load min (MiB) |
|---|---|---|---|---|---|---|---|---|
| f16 | 2169 | 87.1 | 106.3 | 54.5 | 97.9 % | 9/9 | 3/3 | 1676 (CUDA2) |
| q8_0 | 2110 | 86.1 | 105.0 | 56.1 | 98.0 % | 9/9 | 3/3 | 1866 |
| q4_0 | 2115 | 85.2 | 104.8 | 55.9 | 98.2 % | 9/9 | 3/3 | 2106 |

(Acceptance is high here because the long-prompt answers are partly numeric sequences; see J6 for real-code acceptance.) KV type does not change MTP behaviour.

## 4. Third GPU and the KV question
**Yes.** On 2 GPUs 128K could only run with q4_0 (and spilled 773 MiB of experts to host, 1480 MiB with MTP-3; f16 KV at 128K on 2 GPUs was not tested). On 3 GPUs **f16 KV at 128K, with or without MTP, keeps all non-PLE weights, KV and compute buffers on GPU**, with ≥ 1.7 GiB headroom, and is slightly *faster* than q4_0 (no de-quantisation cost). Higher-precision KV has no performance cost here.

## 5. `-ub 2048` with f16 KV at 128K (MTP OFF)
PP **3824** (sd 14), TG long 57.4, TTFT **31.0 s**, needle 9/9, 0 invalid; free after load 1984/2463/2008 MiB; peak 10.0 GiB per GPU; avg power 366 W. +10 % PP over `-ub 1024` (3465). This is the long_context candidate.

## 6. Prompt-cache reuse, long session, overflow (`phase_j7_session.py`, 128K f16, `--cache-ram 8192`)
| | MTP OFF (`-ub 2048`) | MTP-2 (`-ub 512`) |
|---|---|---|
| cold 52.7K-token prompt | 14.4 s | 23.5 s |
| same prompt again (cache_n 52 656 → 39 new tokens) | **0.24 s** | 0.26 s |
| second variation, 30 new tokens | 0.22 s | 0.25 s |
| 11-chunk growing session (~10K tokens/chunk) to 115.6K tokens: TTFT per new chunk | 3.3–4.4 s | 4.4–5.9 s |
| recall of needle after chunks 3 / 7 / 10 | all found | all found |
| recall TTFT with 99.9 % of prompt cached | 0.26–0.31 s | 0.31–0.35 s |
| VRAM growth during session (MiB, per GPU) | +24 | +6…+12 |
| overflow (151 302-token prompt, ctx 131 072) | HTTP 400 `exceed_context_size_error`, server stays healthy | same |
| near-full prompt (130 635 tokens) | accepted; `finish=length` | accepted; `finish=length` |
| short request after overflow | OK, TG 67.3 | OK, TG 107.4 (draft 260/260) |
| `/health` after test | 200 | 200 |

Prompt-cache reuse works across all session depths; context overflow is rejected cleanly (no crash, no corruption). Note: llama.cpp rejects over-length prompts rather than silently truncating, so OpenCode compaction must keep requests under the limit (the agent profile's 131072 limit with ~15 % compaction buffer remains appropriate).

## 7. Extended context (EXPERIMENTAL; MTP OFF, `-ub 1024`, 1 rep per depth)
| Config | loads fully on GPU | free after load (MiB) | PP | TG long | TTFT | needle 10/50/90 % | tool | tg_short |
|---|---|---|---|---|---|---|---|---|
| 192K q4_0 | yes | 2536 / 3261 / 2624 | 3224 | 53.0 | 55.2 s | OK / **FAIL (tag found, 20-number sequence wrong)** / OK | OK | 66.5 |
| 192K q8_0 | yes | 2176 / 2781 / 2264 | 3220 | 53.2 | 55.3 s | OK / OK / OK | OK | 66.3 |
| 256K q4_0 | yes | 2066 / 2747 / 2154 | 3070 | 50.1 | 77.2 s | OK / OK / OK | OK | 66.4 |
| 256K q8_0 | yes | **1586 / 2107 / 1674** | 3062 | 50.3 | 77.4 s | OK / OK / OK | OK | 66.1 |

* 90 % fill = 177.7K / 236.8K tokens. 0 experts on host, ≤ 10.7 GiB VRAM per GPU.
* One 192K q4_0 sequence failure (1 of 12 extended needle rows overall) means extended contexts are **not** validated to the 9-needle standard; they remain an experimental profile. With 1 rep per depth these results are indicative only. PPL, f16 KV and MTP at 192K/256K: NOT TESTED. Model's native trained context length was not re-verified against the GGUF metadata in this phase.
* Cold-fill time (55–77 s) and the fact that headroom at 256K q8_0 is only 1.6 GiB make 256K impractical for production.

## 8. Conclusions
| Question | Answer |
|---|---|
| Best 128K KV cache | **f16** (fastest, most accurate, fits with ≥ 1.7 GiB headroom, 0 host offload). q8_0 is the safe fallback when more headroom is wanted; q4_0 only buys ~0.5 GiB/GPU. |
| Does GPU #3 enable higher-precision 128K KV? | Yes — see §4. |
| Larger context? | 192K / 256K load fully and pass 11/12 needle rows with q4_0/q8_0 — experimental only. |
| Caveats | MTP + f16 leaves only 1.7 GiB on CUDA2; `-ub` must stay 512 with MTP (J5). Tool-calling at 128K validated in all configs (3/3). |
