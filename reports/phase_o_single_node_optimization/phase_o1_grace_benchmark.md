# Phase O1 — Baseline & interactive_grace_s Benchmark

Status: **PASS (measurement complete; two limitations noted in §7)**. All numbers come from real runs against the real unified llama-server (one Qwen4-35B-A3B instance, 3 × RTX 3060, NP=1, MTP-2, ctx 131072, KV f16/f16, FA on, mmproj F16, port 8091) through the **frozen Phase N final Gateway** (`backups/phase_n_final/`, port 8088). Frame content is synthetic (Phase L scene images), not real devices.

Raw data: `results/phase_o/o_O1_*.json` (per-cell result), `o_O1_*_samples.json` (2-second GPU/CPU/RAM telemetry), `logs/o1_*.log`, `logs/o1_matrix.log`, `logs/o1_repeats.log`. Consolidated table: `benchmark_results.csv`.

## 1. Phase N inputs reviewed

`phase_n_final_summary.md`, `phase_n6_concurrency_benchmark.md`, `phase_n7_vision_scheduler_report.md`, `phase_n9_stability_report.md`, `phase_n10_deployment_report.md`, `optimal_gateway_config.yaml`. Relevant Phase N facts that this phase re-measures:

* Coding TG ≈ 81–82 tok/s with MTP-2 through the Gateway; E2E for 2 agents ≈ 6.9 s.
* `interactive_grace_s = 20` gives ≈ 0 % camera analysis while an agent keeps working; `2` gave 30/61 frames analysed but E2E +59 %.

## 2. Method

* One cell = 300 s of load. The workload threads:
  * **Coding agent**: 6-turn sessions; the system prompt carries 24 000 characters of project text and each turn appends 9 000 more (the history grows over the session and is prefix-cached), `max_tokens 200`, streamed, with `X-Session-Id`; **3 s think-time** between turns (a real agent has variable tool latency — this is a *fixed*, rather aggressive pattern). Every answer must start with `CODE <random 6-digit secret from the system prompt>` — this is the correctness check.
  * **Camera** (×1 or ×2): 1280×720 frame every 5 s, `scene=alternate` (every frame differs from the previous one — the worst case for any motion filter), Latest-Frame-Wins, TTL 10 s.
  * **Printer**: frame every 15 s (motion gate off for printers).
  * **Interactive vision** (S6): a loop of image/count/OCR/multi-image requests with 2 s think-time, graded for correctness.
* Scenarios: S1 one coding agent; S2 two coding agents; S3 agent + 1 camera; S4 agent + 2 cameras; S5 agent + camera + printer; S6 agent + interactive vision. Grace values 0, 2, 5, 10, 15, 20 s for S3–S5. S1/S2/S6 contain no background work, so grace cannot influence them; they were run at the two extremes (0 and 20) to prove it.
* 31 cells × 300 s = 2 h 35 min of load, 1 241 coding turns. Repeats: S1 g20, S2 g20, S6 g20, S3 g0, S3 g2, S4 g0, S5 g0 (2 runs each). **NOT run:** repeats of S5 g2, S2 g0, S6 g0, S4 g2 — a host/session restart interrupted the repeat batch; these cells have 1 run.
* Metric definitions: *analysis rate* = frames analysed by the LLM / frames submitted; *max observation gap* = longest time during the 300 s window in which a camera had no completed analysis (**300 = no frame was ever analysed in the window**). PP/TG are llama.cpp `timings` of the coding requests (PP is of the uncached part of the prompt).

## 3. Reference (no background load)

| Scenario | runs | coding OK | TG tok/s | PP tok/s | TTFT s | E2E mean s | E2E p95 s | E2E p99 s | queue s |
|---|---|---|---|---|---|---|---|---|---|
| S1 one agent (g0 ×1, g20 ×2) | 3 | 122/122 | 80.8 | 1931 | 2.63 | **4.50** | 8.6–8.9 | 8.7–9.0 | 0 |
| S2 two agents (g0 ×1, g20 ×2) | 3 | 175/182 | 80.4 | 1924 | 5.22 | 7.13 | 13.1–13.7 | 15.9–16.1 | 2.1 |

The S1 E2E varies 4.42–4.66 s between identical runs (±3 %), so **differences below ≈ 5 % are noise**. Two agents share one slot, so each request waits ≈ 2.1 s behind the other's (serial execution, NP=1): E2E 7.1 s vs 4.5 s is queueing, not slower generation (TG unchanged).

## 4. Grace matrix (means over repeats; "E2E Δ" is vs the S1 mean 4.50 s)

Coding correctness is 100 % unless stated in §7. TG stays 80–83 tok/s in every cell, i.e. **background vision never slows token generation, it only delays *when* a coding request starts**.

### S3 — agent + 1 camera (5 s)

| grace s | runs | TG | TTFT s | E2E mean s | E2E Δ | E2E p95 s | E2E p99 s | queue s | frames sub → analysed | analysis rate | max obs gap s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2 | 82.0 | 3.08 | 5.03 | **+11.8 %** | 8.12 | 8.87 | 0.36 | 122 → 76 | 62.3 % | 12 |
| 2 | 2 | 81.4 | 5.45 | 7.35 | **+63 %** | 10.88 | 11.00 | 2.67 | 121 → 59 | 48.7 % | 16 |
| 5 | 1 | 82.8 | 2.67 | 4.51 | +0.2 % | 8.31 | 8.77 | 0.00 | 61 → 1 | 1.6 % | 300 |
| 10 | 1 | 82.2 | 2.65 | 4.42 | −1.8 % | 8.87 | 9.36 | 0.00 | 61 → 0 | 0 % | 300 |
| 15 | 1 | 79.8 | 2.62 | 4.46 | −0.9 % | 8.33 | 9.13 | 0.00 | 61 → 0 | 0 % | 300 |
| 20 | 1 | 81.8 | 2.65 | 4.76 | +5.8 % | 8.62 | 9.15 | 0.00 | 61 → 0 | 0 % | 300 |

### S4 — agent + 2 cameras

| grace s | runs | TG | E2E mean s | E2E Δ | E2E p95 s | E2E p99 s | queue s | frames sub → analysed | analysis rate | max obs gap s |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2 | 82.1 | 5.06 | **+12.4 %** | 8.38 | 8.72 | 0.38 | 244 → 79 | 32.4 % | 67 |
| 2 | 1 | 80.8 | 7.05 | **+57 %** | 10.30 | 10.50 | 2.70 | 122 → 30 | 24.6 % | 78 |
| 5 | 1 | 79.8 | 4.25 | −5.6 % | 7.72 | 8.45 | 0.00 | 122 → 1 | 0.8 % | 300 |
| 10 | 1 | 81.6 | 4.73 | +5.1 % | 8.99 | 9.12 | 0.00 | 122 → 1 | 0.8 % | 300 |
| 15 | 1 | 82.7 | 4.55 | +1.1 % | 8.53 | 9.38 | 0.00 | 122 → 0 | 0 % | 300 |
| 20 | 1 | 83.9 | 4.53 | +0.7 % | 8.90 | 9.55 | 0.00 | 120 → 0 | 0 % | 300 |

### S5 — agent + 1 camera + printer (15 s)

| grace s | runs | TG | E2E mean s | E2E Δ | E2E p95 s | E2E p99 s | queue s | frames sub → analysed | analysis rate | max obs gap s |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2 | 82.8 | 6.07 | **+35 %** | 9.65 | 10.06 | 1.67 | 163 → 104 | 63.8 % | 23 |
| 2 | 1 | 81.0 | 7.00 | **+56 %** | 10.43 | 11.17 | 2.29 | 82 → 31 | 37.8 % | 41 |
| 5 | 1 | 82.3 | 4.56 | +1.3 % | 8.16 | 8.37 | 0.00 | 81 → 2 | 2.5 % | 300 |
| 10 | 1 | 81.8 | 4.28 | −4.9 % | 8.10 | 8.92 | 0.00 | 82 → 1 | 1.2 % | 300 |
| 15 | 1 | 80.8 | 4.41 | −2.0 % | 7.97 | 8.49 | 0.00 | 82 → 1 | 1.2 % | 300 |
| 20 | 1 | 81.4 | 4.45 | −1.1 % | 8.79 | 9.33 | 0.00 | 82 → 1 | 1.2 % | 300 |

### S6 — agent + interactive vision (no background work; grace cannot act)

| grace | runs | coding OK | TG | E2E mean s | E2E Δ | E2E p95 s | E2E p99 s | queue s | vision OK | vision E2E s |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 37/37 | 81.0 | 5.25 | +17 % | 8.36 | 10.03 | 0.54 | 46/46 | 4.65 |
| 20 | 2 | 69/75 | 80.7 | 5.16 | +15 % | 8.17 | 9.68 | 0.48 | 90/90 | 4.71 |

Interactive vision is P0 like the agent, so the two simply share the slot FIFO; the +15–17 % E2E on the agent is the price of letting a second *interactive* client work, and is independent of grace.

## 5. GPU / CPU / RAM during the cells

| | measured over all 31 cells |
|---|---|
| VRAM peak per GPU | GPU0 10.3 GB, GPU1 8.6 GB, GPU2 10.3 GB of 12.0 GB (each cell's first-vs-last sample differs by ≤ 100 MiB on GPU1 and 0 on GPU0/GPU2; no growth trend) |
| GPU utilisation (mean of the 3 GPUs) | 18–36 % (layer split: the GPUs work one after another) |
| GPU temperature max | 67 °C |
| GPU power (sum of 3 GPUs, mean) | ≈ 190–200 W coding only, 200–240 W with vision work |
| CPU (whole host, mean) | 4–10 % (backend ≈ 150 % of one core, Gateway ≈ 0 %) |
| RAM | backend RSS ≈ 15.5–16 GB; ≈ 50 GB available; swap 0 |
| Backend errors / unhealthy samples / OOM / CUDA errors | 0 |

PCIe traffic: not collected per cell in this phase (NOT TESTED; Phase N4 sampled PCIe counters).

## 6. Findings

1. **Coding Agent TG is unaffected by anything in this matrix** (80–83 tok/s in all cells; target ≥ 78: met).
2. **The grace value is a cliff, not a dial.** With the agent's 3 s think-time, any grace ≥ 5 s means the backend is never "idle for grace seconds", so cameras get **0–2.5 % analysis and a 300 s observation gap**, and the agent is not slowed (E2E within ±6 % of reference = noise). Grace 20 (the Phase N default) is therefore a *"protect the agent completely"* setting with no camera coverage under continuous coding.
3. **Grace 0** gives the best coverage (S3 62 %, S4 32 %, S5 64 %, max gaps 12–67 s) but the agent pays **+12 % (1–2 cameras) and +35 % (with the unfiltered printer)** E2E — above the ≤ 10 % target. Mechanism: the P2 job that was started in the agent's 3 s gap must finish (non-preemptive) before the next agent request starts: a 1280×720 frame costs ≈ 2.5–3 s.
4. **Grace 2 is worse than 0 on both axes** (E2E +57–63 %, coverage 25–49 %): the camera job is started late in the gap and overlaps the next agent turn. There is no monotone trade-off between 0 and 5; the useful operating points are the two extremes, which motivates the Phase O2 boundary-slot/budget design (bounded coverage at a bounded cost) instead of a pure grace timer.
5. **No grace value reaches both goals** (coverage ≥ 30 % *and* agent E2E ≤ +10 %) with the always-changing (`alternate`) camera scene. With grace 0 and 1 camera the agent is at +12 % (noise ±5 %) — close to, but not within, the target.
6. The two-agent case is queueing-bound (E2E 7.1 s) regardless of grace; 2 agents' TG stays 80 tok/s.

## 7. Correctness incidents (not hidden)

* 14 of 1 241 coding turns (1.1 %) did not start with the expected `CODE <secret>`: S2 g20 run 1 (6 turns = one whole session), S6 g20 run 1 (6 turns = one whole session), S2 g0 (1 turn), S4 g15 (1 turn). HTTP status was 200 for all of them (not transport errors).
* The answer text was captured only after the first O1 cells had run. Captured examples: S4 g15 turn 4 `CODE SC-agent1-1523…` (4 of 6 digits copied); and, in the later Phase O2 S6 run (same harness, 6/37 failing turns = one whole session), `CODE 243902` — the model dropped the `SC-agent1-` prefix of the secret but (apparently) kept the digits. The secret that was expected in that run was not recorded, so *digit equality is not verified*; from now on the harness stores `expected` and `digits_match` for every failure.
* The whole-session failures follow one pattern: a wrong or reformatted answer in turn 1 is appended to the history and echoed in turns 2–6. The failure is therefore an LLM format/recall variance on a random string, **not a cache or Gateway fault** — this is the best-supported hypothesis, and for the two original O1 whole-session failures (S2 g20 run 1, S6 g20 run 1) it is **unverified** because their answer text was not captured.
* The two failing cells were repeated (S2 g20 run 2: 59/59; S6 g20 run 2: 37/37). The wrong answers did not correlate with grace (they occurred at 0, 15 and 20) or with vision load, and **no cross-session leak was detected by the harness** (`leaks` scan empty in all cells: it searches the first 300 characters of each answer for secrets belonging to a *different* agent; it does not cross-check successive sessions of the same agent — the dedicated leak probe is in Phase O5).
* Wrong-answer rate: 1.1 % of coding turns in O1 (strict checker: the exact `CODE SC-<agent>-<digits>` string is required). Reported as a model-quality/format limitation, not a Gateway fault; the O5 session-isolation tests use a different, stricter probe.

## 8. Conclusion / decision input for O2

| Goal | Result |
|---|---|
| Baseline coding performance re-established | TG 80.8 tok/s, E2E 4.50 s (S1); 2 agents 7.13 s |
| Best grace for the agent | ≥ 5 s (agent unaffected) — but 0 camera coverage |
| Best grace for coverage | 0 s — E2E +12 % (cameras) / +35 % (with printer) |
| Both | **not reachable with grace alone** → Phase O2 adaptive modes (agent / balanced / vision), CPU pre-filtering (O3) and fairness/anti-starvation (O4) |

Chosen O2 starting points: **Agent mode ≙ grace 20 + bounded boundary slots**, **Balanced mode ≙ grace 20 + larger boundary budget and a shorter max gap**, and a **grace 0 variant** as the reference for max coverage.
