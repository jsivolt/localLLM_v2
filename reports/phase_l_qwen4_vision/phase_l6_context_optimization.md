# Phase L6 — Multimodal Context Optimization

Config: 3 × RTX 3060 12 GB, layer split auto, `-fitt 64`, vision encoder (mmproj-F16) on CUDA0, `-ub 2048 -b 2048`, `-fa on`, `-np 1`, MTP off, thinking off, temperature 0, `cache_prompt=false`. Best GPU configuration from L5.
Harness: `tools/l_l6.py` (rows in `benchmark_results.csv`, phase `L6`; allocation per run in `results/phase_l/l6_alloc.json`). 12 server instances = 4 contexts × 3 KV types, every one started and completed every request (**0 start failures, 0 OOM, 0 failed requests**).

Tests per (context, KV):

| Test | Content | Reps | Check |
|---|---|---:|---|
| single_short | 1 UI screenshot (1920×1080 → 2040 tokens) + short question | 3 | 4 facts from the screenshot |
| multi_short | 3 images (≈ 6.2K tokens) + short question | 3 | which-image / differences |
| single_long | real-text document filled to ≈ 88 % of the context + needle at 50 % depth + 1 image after the document | 2 | image answer **and** needle |
| multi_long | same document + 3 images (diff pair + one more) | 2 | image answers **and** needle |
| capacity | N 1080p images, N = ⌊(0.9·ctx − 400)/2040⌋ (3 / 14 / 28 / 57) filling ≈ 76–90 % of ctx | 1 | requested image index / fact |

Needle was placed at the 50 % depth only (the full 10/50/90 % sweep is Phase J7 territory for text; **NOT TESTED** here for the vision case). Each long/capacity cell was repeated 2× (capacity 1×) rather than 3× because of the run time (capacity at 128K = 110 s per request) — treat those as single observations.

## 1. Results

Every cell: success 100 %, accuracy score **1.00**, needle retrieved. Because accuracy is identical everywhere, the comparison reduces to speed and memory.

### 1.1 Context × KV — speed (means of the reps)

| Ctx | KV | single_short TTFT s / TG | multi_short TTFT s / TG | single_long: prompt tok → TTFT s / PP tok/s / TG | capacity: images → TTFT s (≈PP) / TG |
|---|---|---|---|---|---|
| 8K | f16 | 2.15 / 59.9 | 5.64 / 54.0 | 6628 → 3.34 / 2032 / 62.5 | 3 → 5.71 / 52.1 |
| 8K | q8_0 | 2.16 / 58.9 | 5.68 / 47.7 | 6628 → 3.40 / 1997 / 60.5 | 3 → 5.80 / 46.1 |
| 8K | q4_0 | 2.15 / 60.6 | 5.66 / 50.0 | 6628 → 3.40 / 1995 / 59.5 | 3 → 5.82 / 48.1 |
| 32K | f16 | 2.14 / 59.6 | 5.63 / 53.7 | 28 255 → 8.69 / 3286 / 58.4 | 14 → 26.0 (1137) / 48.6 |
| 32K | q8_0 | 2.15 / 58.8 | 5.66 / 47.3 | 28 255 → 8.81 / 3239 / 60.8 | 14 → 26.3 (1127) / 46.8 |
| 32K | q4_0 | 2.15 / 60.6 | 5.66 / 50.0 | 28 255 → 8.79 / 3247 / 59.1 | 14 → 26.3 (1128) / 49.8 |
| 64K | f16 | 2.14 / 59.9 | 5.62 / 54.2 | 57 000 → 15.46 / 3711 / 59.7 | 28 → 52.6 (1125) / 49.2 |
| 64K | q8_0 | 2.16 / 58.9 | 5.67 / 47.4 | 57 000 → 15.75 / 3642 / 58.8 | 28 → 53.1 (1113) / 45.8 |
| 64K | q4_0 | 2.15 / 60.6 | 5.66 / 50.4 | 57 000 → 15.72 / 3649 / 57.3 | 28 → 53.1 (1114) / 48.5 |
| 128K | f16 | 2.14 / 60.1 | 5.63 / 54.3 | 114 834 → 30.42 / 3791 / 55.9 | 57 → 110.1 (1091) / 43.0 |
| 128K | q8_0 | 2.15 / 59.0 | 5.68 / 47.7 | 114 834 → 30.98 / 3722 / 53.7 | 57 → 111.3 (1079) / 44.8 |
| 128K | q4_0 | 2.15 / 60.4 | 5.66 / 49.8 | 114 834 → 30.97 / 3722 / 55.1 | 57 → 111.2 (1080) / 42.3 |

(TG in tok/s. multi_long rows are within ±2 % of single_long in every cell — e.g. 128K f16: 114 720 tok, TTFT 30.7 s, PP 3753, TG 53.4 — see the CSV.)

Observations (measured, not all explained):
- **Context size barely affects image latency.** A 1080p image costs TTFT 2.14–2.16 s at every context from 8K to 128K, and short-prompt TG is 59–60 tok/s regardless of context. Only filling the context costs time: ≈ 3.3–3.8 K tok/s text prefill (PP rises with length because fixed overheads amortize) and TG falls 62 → 56 tok/s at 115K tokens (f16).
- **Image-heavy prompts are encoder-bound, not context-bound:** capacity runs prefill at ≈ 1.1 K tok/s (about 3.4× slower than the same number of text tokens). 57 images = 110 s, i.e. **≈ 1.93 s per 1080p image** when batched in one request (more than the 0.93 s single-image encode time of L3/L5, since decoding the image tokens adds to it).
- **KV type does not change prefill speed** (differences ≤ 2 %) and **q8_0/q4_0 are not faster for TG** at any context. In the 3-image short test f16 is *faster* (53.7–54.3 vs 47.3–47.7 q8_0 / 49.8–50.4 q4_0 tok/s, i.e. −12 % / −8 %, consistent across all 4 contexts, 3 reps each); in the single-image test there is no difference. I did not isolate the cause (likely quantised-KV attention kernels for the mixed image/text positions).

### 1.2 Memory (nvidia-smi peak per GPU across the cell's requests, MiB of 12 288)

| Ctx | KV | CUDA0 | CUDA1 | CUDA2 | KV cache total MiB | Compute bufs (per GPU, MiB) | Min. headroom |
|---|---|---:|---:|---:|---:|---|---:|
| 8K | f16 | 9731 | 7738 | 8493 | 200 | 645 / 774 / 773 | 2557 (CUDA0) |
| 8K | q4_0 | 9689 | 7684 | 8451 | 56 | 645 / 774 / 773 | 2599 |
| 32K | f16 | 10 009 | 8074 | 8771 | 800 | 742 / 871 / 870 | 2279 |
| 32K | q8_0 | 9897 | 7928 | 8659 | 425 | 742 / 871 / 870 | 2391 |
| 32K | q4_0 | 9837 | 7848 | 8599 | 225 | 742 / 871 / 870 | 2451 |
| 64K | f16 | 10 379 | 8524 | 9141 | 1600 | 872 / 1001 / 1000 | 1909 |
| 64K | q8_0 | 10 245 | 8318 | 9007 | 850 | 963 / 1092 / 1091 | 2043 |
| 64K | q4_0 | 10 125 | 8158 | 8887 | 450 | 963 / 1092 / 1091 | 2163 |
| **128K** | **f16** | **11 221** | 9526 | 9983 | 3200 | 1211 / 1340 / 1339 | **1067** |
| 128K | q8_0 | 11 057 | 9214 | 9819 | 1700 | 1495 / 1624 / 1623 | 1231 |
| 128K | q4_0 | 10 817 | 8894 | 9579 | 900 | 1495 / 1624 / 1623 | 1471 |

(8K q8_0 is not listed — it is between the f16 and q4_0 rows; every run is in `l6_alloc.json` and the CSV. Full weights are identical in every run: CUDA0 7581 / CUDA1 6641 / CUDA2 7436 MiB, CUDA_Host 333 MiB, PLE CPU_Mapped 10 987 MiB.)

- **128K f16 fits with all backbone weights on GPU and the vision encoder on CUDA0**: peak 11 221 MiB on CUDA0 (91 % of 12 288), 1067 MiB free, through a 115K-token prefill and a 57-image request. No host offload of KV (`--no-kv-offload` not used).
- Quantising the KV frees less than its size suggests: at 128K, q8_0 saves 1500 MiB of KV in total but the compute buffers grow by ≈ 285 MiB per GPU, so CUDA0's peak drops only 164 MiB (q8_0) / 404 MiB (q4_0). On the busiest GPU the saving is ≈ 1.3–3.3 % of the card.
- Vision overhead (+1108 MiB on CUDA0) is constant for every context.

### 1.3 Multi-image capacity

| Ctx | 1080p images requested (90 % fill) | Result | Max tested |
|---|---:|---|---|
| 8K | 3 | all 3 correct | — |
| 32K | 14 | correct | 14 |
| 64K | 28 | correct | 28 |
| 128K | 57 | correct (all KV types) | 57 |

Each 1080p image = 2040 tokens, so capacity ≈ ⌊(ctx − text) / 2040⌋: ≈ 3 / 14 / 28 / 57 at the tested fill levels. Higher resolution does not raise the cost beyond ≈ 2.1 K tokens per image (the processor caps the image at about 2116 tokens, see L3), so lowering resolution (640×360 = 220 tokens, 1280×720 = 880 tokens) is the only way to fit more images — at an accuracy cost (L3). The limit of *more* images than the 90 % fill was not probed (NOT TESTED).

## 2. Correctness / stability
- 12 × 3 reps single_short + 3 reps multi_short, 2 reps long, capacity: 100 % success; no corrupted or empty outputs; needle at 50 % retrieved in every long run (48/48 observations: 12 configs × {single_long, multi_long} × 2 reps).
- Long-context numerical stability at 115K tokens with f16/q8_0/q4_0 KV: same answers. Perplexity was not measured in this phase (see Phase J7 for text PPL per KV type).

## 3. Best context / KV combination

| Use | Recommended | Why |
|---|---|---|
| General vision, ≤ 28 images | **64K, f16 KV** | 28 × 1080p images fit; 1.9 GiB headroom on the encoder GPU; fastest TG (59.9 / 54.2) |
| Maximum capacity | **128K, f16 KV** | measured stable with 57 images and 115K tokens; 1067 MiB headroom; no speed penalty vs smaller ctx for short requests |
| Reduce memory pressure at 128K | 128K, q4_0 KV | +404 MiB headroom; accuracy unchanged on these tests, but ≈ 8 % slower TG for multi-image requests |
| 8K / 32K | no reason to quantise | f16 is fastest and memory is ample |

**Best overall: 128K context, f16 KV** — it costs nothing for short requests and the third GPU provides the memory; fall back to q4_0 KV only if CUDA0 headroom (currently ≈ 1 GiB) is needed for something else. For a context that must co-exist with MTP see L7.

## 4. `-ub` for vision (corrects an assumption)
Phase J's `agent_3gpu` uses `-ub 512`. I had assumed image tokens must fit in `n_ubatch`. Test (3 GPU, 32K, f16, same landscape image at 640/1280/1920 px, one request each): **`-ub 512` and `-ub 1024` both served all three resolutions (252 / 912 / 2072 prompt tokens), 1080p TTFT 1.88 s at both** versus 2.10 s at `-ub 2048` in L5. So images are not limited by `-ub` in this build; a Phase J profile with `-ub 512` can serve vision unchanged. Single sample per setting — treat the 0.2 s as unconfirmed, not as a proven gain. (Image description text not scored.)

## 5. Limits / NOT TESTED
- Needle at 10 % and 90 % depths with images; 3-rep long-context cells; > 90 % fill; perplexity with images; 192K/256K contexts with vision.
- Server was `-np 1`; parallel slots would divide the context and were not tested here.
