# Phase N6 — Continuous Batching Benchmark

Host AI-06 · 3 × RTX 3060 12 GB · Qwen4-35B-A3B UD-Q4_K_M · layer split · ctx 131072 · KV f16 · MTP-2 · mmproj F16 · `-ub 512` · `--fit-target 64`
Everything below was measured through the Inference Gateway (8088) against the one unified llama-server (8091). Production port 8090 was not touched.

## 1. Configurations

| Label | llama-server | Per-slot context (read from `/slots`) | Notes |
|---|---|---:|---|
| N6-A `np1_mtp2` | `-np 1` | 131072 | recommended baseline |
| N6-B `np2_kvu_mtp2` | `-np 2 -kvu` | 131072 (both slots) | unified KV pool of 131072 tokens shared by the slots |
| N6-C `np4_kvu_mtp2` | `-np 4 -kvu` | 131072 (all four slots) | same pool |
| extra `np2_kvu_mtp0` | `-np 2 -kvu`, MTP off | 131072 | 4 scenarios only, to separate the MTP effect |

**Context capacity per session.** With `-kvu` every slot reports `n_ctx = 131072`, but the 131072 KV cells are one shared pool. One session can use the full 128K; two sessions cannot both hold 128K at the same time. Without `-kvu` the context would be split (`ctx / np` = 65536 at np=2, 32768 at np=4). That would cut the Coding Agent's context, so it was **not run** (NOT TESTED) and was not chosen without user confirmation.

**VRAM.** KV is allocated once, so the number of slots barely changes VRAM. Peak per GPU (MiB): np1 10305 / 8560 / 10299 · np2 10321 / 8570 / 10311 · np4 10375 / 8620 / 10355. The np4 increase is about 70 MiB per GPU (recurrent state and compute buffers). Free VRAM at np4 is still above the gateway's 1200 MiB warning line. MTP costs about 1.3 GiB on GPU2 (np2 MTP-off peak on GPU2: 8967 MiB). No OOM and no CUDA error occurred in any run.

## 2. Method

Each scenario runs 3 repetitions with identical payloads (unique text prefixed to defeat prompt/image caching). A request counts as a success only if the answer passes a content check (needle code, shape counts, JSON fields, tool call with the right file, and so on). GPU VRAM, utilisation and power are sampled during each run. Queue wait comes from `/api/tasks/{id}`.

Scenarios: `solo_*` (coding, image, camera, video), `text_text`, `text_image`, `image_image`, `text_video`, `coding_camera`, `multi_stream` (4 streaming clients), `tool_tool` (3 concurrent tool calls), `mtp_vision` (coding + 2 images with MTP-2), `burst20` (20 short requests from 4 clients).
Raw data: `results/phase_n/n6_<label>.json`, `benchmark_results.csv`, `n6_summary.json`.

## 3. Results

### 3.1 Request success (checked correct)

| Config | requests | correct | success | failures |
|---|---:|---:|---:|---|
| np1 MTP-2 | 135 | 134 | 99.3 % | 1 burst20 request |
| np2 MTP-2 | 135 | 135 | 100 % | none |
| np4 MTP-2 | 135 | 132 | 97.8 % | 1 tool call, 2 burst20 requests |
| np2 MTP-off (4 scenarios) | 24 | 24 | 100 % | none |

All 4 failures were HTTP 200 with a well-formed answer that did not follow the instruction. The tool request asked "which file?" instead of calling the tool. In the burst failures the number was not the first thing in the answer (for example "I need to compute 894 + 711."). The model is run in non-thinking mode and this happens occasionally at every np. Four failures in 429 requests cannot be tied to the slot count, so no causal claim is made. np4 is slightly below the ≥99 % target in this run. np1 and np2 are at or above 99 %.

### 3.2 Coding Agent (TG) while something else runs

"TG drop" = the coding request's generation speed vs the same request alone in the same config (`solo_coding`: np1 79.6, np2 79.7, np4 77.4 tok/s).

| Scenario | np1 TG drop | np2 TG drop | np4 TG drop | np2 MTP-off TG drop |
|---|---:|---:|---:|---:|
| text + text | 0.0 % | **27.1 %** | **27.9 %** | 20.6 % |
| text + image | 1.5 % | 3.0 % | 3.3 % | 2.4 % |
| text + video | -3.1 % | 3.4 % | -2.7 % | not run |
| coding + 2 camera snapshots | -5.3 % | **29.3 %** | **24.5 %** | 23.3 % |
| 4 streaming clients | 2.0 % | **35.3 %** | **55.1 %** | not run |
| coding + 2 images (MTP-2) | 1.8 % | **29.5 %** | 3.6 % | not run |

At np=1 the running request is never slowed. The other request waits, so the interactive cost moves from decode speed to queue time. At np≥2 the GPUs are time-shared and the decode speed of the coding request drops by 20–35 %. MTP-off shows the same drop (21–23 %), so it comes from sharing the GPU, not from MTP. The Coding Agent target of ≤10 % degradation is met only at np=1.

### 3.3 Latency of the second request (seconds, mean of 3 reps)

| Scenario / role | np1 queue / TTFT / e2e | np2 queue / TTFT / e2e | np4 queue / TTFT / e2e |
|---|---|---|---|
| coding + coding (second) | 5.21 / 7.12 / 10.41 | 0.00 / 4.31 / 8.54 | 0.00 / 3.89 / 7.79 |
| coding + image (image) | 5.10 / 7.24 / 7.42 | 0.00 / 3.55 / 3.93 | 0.00 / 3.73 / 3.93 |
| coding + camera (camera 1) | 4.58 / 5.73 / 6.05 | 0.00 / 2.12 / 2.63 | 0.00 / 2.24 / 3.72 |
| image + image (second) | 2.22 / 3.25 / 3.50 | 0.00 / 3.08 / 3.42 | 0.00 / 3.00 / 3.31 |
| 3 concurrent tool calls (third) | 1.20 / 1.61 / 1.81 | 0.98 / 1.46 / 1.88 | 0.00 / 0.93 / 1.51 |
| solo coding (reference) | 0.00 / 2.04 / 5.25 | 0.00 / 1.87 / 5.00 | 0.00 / 1.83 / 5.25 |
| solo camera (reference) | 0.00 / 1.01 / 1.33 | 0.00 / 0.99 / 1.31 | 0.00 / 1.00 / 1.32 |

Prefill speed also falls under concurrency. Coding PP is about 2000 tok/s alone and 900–1400 tok/s when two requests prefill together. The text + video case is serialised by the gateway at every np because the video is a P3 task held behind interactive work (queue 25 s). It is not a backend effect.

### 3.4 Aggregate throughput and burst latency

| Scenario | np1 | np2 | np4 |
|---|---:|---:|---:|
| text + text (tok/s) | 48.9 | 59.6 | 60.4 |
| 4 streaming clients (tok/s) | 47.4 | 60.4 | 70.4 |
| burst20 (tok/s) | 64.4 | 79.6 | 96.8 |
| burst20 p50 / p95 / p99 e2e (s) | 9.23 / 16.44 / 18.08 | 7.66 / 13.18 / 13.90 | 6.35 / 11.14 / 11.62 |
| burst20 queue p50 / p95 (s) | 8.43 / 15.87 | 5.95 / 12.01 | 4.03 / 9.37 |

Continuous batching raises aggregate decode throughput by about 24 % (np2) and 50 % (np4) on short requests (burst20). For two long coding requests (text + text) the gain is only 22–24 %, because prefill-bound work does not batch well.

### 3.5 Long context (about 122K real-text tokens) on np=4 with `-kvu`

| Step | Result |
|---|---|
| Cold prefill, 122,045 tokens, needle at 50 % | TTFT 57.4 s, PP 2139 tok/s, TG 79.2 tok/s, needle correct |
| Same session, warm follow-up | cache_n 122,041; TTFT **0.18 s**; needle correct |
| Camera snapshot sent 20 s into a second 122K prefill | camera correct, TTFT 5.0 s, e2e 14.9 s (decode 2.7 tok/s while the big prefill ran); coding TTFT 60.4 s (+5 %), needle correct |
| Pool pressure, **before** KV admission: A = 122K, B = 62K from a second client | both finished and correct, but A TTFT 87 s (+52 %) and B decode **1.2 tok/s**, e2e 109 s: the pool was overcommitted |
| Pool pressure, **after** KV admission: same load | A TTFT 58.1 s (unchanged); B waited and then ran at full speed (TG 76.5 tok/s, e2e 84 s) |

The Coding Agent's 128K context is preserved with `-kvu`. The overcommit case is the main hazard of np>1: nothing in llama-server stops two sessions from asking for more cells than the pool holds. Fix, added to the Gateway (`kv_pool_tokens` in `configs/gateway.yaml`, `BackendRegistry.select`): a request is started only if the estimated tokens of all running requests plus its own (input + max output) fit in the pool, or if nothing is running. Unit test added (46 gateway tests pass). Limitation: the estimate is conservative and uses the same estimator as the budget check. A very large request can wait behind a steady stream of small ones.

### 3.6 MTP and batching

- MTP is compatible with continuous batching and with concurrent vision. Draft acceptance stayed at 0.59–0.81 at every np (`mtp_vision`: 0.61 at np2, 0.61 at np4). No incorrect output was attributable to MTP.
- Per-request MTP on/off is **not supported** by this llama.cpp build (commit 22089e2be). Sending `speculative.n_max=0`, a `speculative` object, `n_max`, `draft_max`, `n_draft` or `speculative.type=none` changed nothing: `draft_n` stayed 161 and the speed stayed 68 tok/s in all seven cases. MTP is a server-start setting. Turning it off for background vision would need a second server and is not done.
- Solo coding with MTP off: 64.9 tok/s vs 79.7 with MTP-2 (+23 % for MTP at np2). The cost is 1.3 GiB on GPU2.
- A vision request does not block the batch. At np≥2 the coding request kept 97 % of its TG while an image was encoded; its TTFT rose from about 1.9 s to about 3.9 s. Image TTFT rose from 2.15 s to 3.6 s.

## 4. Conclusions for N10

1. Every config gives one model instance and 131072 tokens per session with `-kvu`. Nothing was lowered.
2. **np=1 plus the Gateway priority queue** is the only config that keeps the Coding Agent at its solo speed (drop 0–5 %). It costs the background request a wait of about one coding request (4.6–5.2 s in this test). It passed the most checks, apart from the one burst failure.
3. np=2 `-kvu` roughly halves the wait of camera/vision requests and adds about 22–24 % aggregate throughput, at a cost of 20–35 % on the Coding Agent's decode speed whenever the two overlap. It needs the KV admission control above.
4. np=4 adds little over np=2 for mixed work and showed the worst streaming-client slowdown (55 %). It is not recommended.
5. If `-no-kvu` were used, the per-session context would shrink. Not tested and not recommended.

## 5. Not tested / caveats

- `-no-kvu` at np=2 and np=4: NOT TESTED (it would shrink the Coding Agent context).
- A 128K-token request at np=2 (only np=4 was used for the 122K tests; the pool mechanics are the same).
- Per-request MTP control through the API: shown unsupported; a patched build was not attempted.
- An earlier np=1 run with flaky checks (test-script problems, not system errors) was discarded and re-run after the checks were fixed; only the re-run is reported.
- The 3 failures at np4 are model-output failures; whether np affects them cannot be decided from 3 samples.
