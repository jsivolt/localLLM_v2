# Phase O4 — Vision Fairness & Anti-Starvation

Status: **mechanisms implemented and unit-tested (66 tests pass); live matrix measured with SIMULATED camera frames** (real cameras BLOCKED, see O6). Observation-gap targets are **NOT met under continuous coding in Agent mode** — reported below, not hidden.

## 1. Mechanisms

| Mechanism | Implementation | Evidence |
|---|---|---|
| Latest Frame Wins | scheduler key = (client, source); a new frame supersedes the queued one (`superseded`) | `pending_per_source_max = 1` in every cell |
| Frame TTL | camera 10 s default; expired frames are dropped from the queue and never sent to the model (`expired`) | 3–8 per cell; no frame older than TTL was analysed |
| Per-source queue limit | 1 ordinary frame per camera; + 1 `#event` slot | `pending_per_source_max = 1` |
| Per-client / global limits | rpm, queue (64 + 16 reserved for P0) | `queue_len_max` 2–3 in all O4 cells (no unbounded queue) |
| Adaptive sampling | `suggested_next_s` hint (2/5/20 s) returned by `/api/vision/frames` | O3 |
| Vision execution budget | boundary-slot budget per mode (agent 5 % of 120 s, balanced 20 %, vision 50 % of 60 s) | O2 |
| Maximum observation gap | per-mode `max_gap_s`; a source whose last completed analysis is older than that is **promoted** (`overdue`) at the next request boundary | counters below |
| Suspect promotion | CPU-detected `scene_change`/`persistent_change` (and, optionally, plain `motion`) frames are promoted at the next boundary, with a per-source cooldown (agent 30 s, balanced 15 s) | counters below |
| Anti-starvation | P2/P3 aging (90 s / 180 s), 300 s starvation threshold, overdue promotion; non-preemptive — a running coding request is never interrupted | O2 |

Rules kept: the suspect signal comes only from CPU pre-processing (never from an LLM result); promotion is never applied to `#event` tasks, P0 tasks, expired frames or while background is paused; superseded/expired frames are never re-submitted; the pending set per source is bounded to 1.

## 2. Test: patrol scene, 1 coding agent + 2 cameras (5 s), grace 20 s, 600 s per cell, single run

Scene `patrol`: static scene (`camera_a` image) with a 3-frame "person appears" episode on `camera_b` every 36 frames → **3 episodes per camera per cell**. `motion_suspect=false` (ms0) is the O2 behaviour; `true` (ms1) additionally treats ordinary motion as a scheduling signal. Frames are SIMULATED. Raw: `results/phase_o/o_O4_S4_*.json`.

| Cell | Coding turns ok | Coding E2E mean / p95 (s) | TG (tok/s) | Camera analysis rate (analysed/submitted) | Of CPU-passed frames | Max gap front / garage (s) | Episodes detected (camera_b analysed/3) front · garage | Overdue / suspect promotions (this cell) |
|---|---|---|---|---|---|---|---|---|
| agent, ms0 | 78/78 | 4.78 / 9.06 | 81.9 | 4.1 % | 6.2 % | 125.4 / 128.2 | 1 · 1 | 8 / 2 |
| agent, **ms1** | 78/78 | 4.71 / 8.49 | 80.6 | **7.4 %** | 11–12 % | 124.4 / 127.0 | **3 · 3** | 6 / 12 |
| balanced, ms0 | 73/73 | 5.22 / 9.26 | 80.3 | 10.7 % | 48–65 % | 71.4 / 71.4 | 3 · 3 | 20 / 6 |
| balanced, ms1 | 71/77 (see below) | 4.83 / 8.26 | 81.2 | 10.7 % | 54–68 % | 65.7 / 71.4 | 3 · 3 | 14 / 12 |

(Promotion counters are gateway-lifetime counters; the second cell of each pair is shown as a delta vs. the first. The Gateway was restarted between the ms0 and ms1 pairs.)

Reference solo coding: E2E 4.50 s, TG 80.8 tok/s (O1 S1). Relative to it: agent ms0 +6.1 %, agent ms1 +4.7 % (inside the ±3–5 % noise), balanced ms0 +15.9 %, balanced ms1 +7.3 %. Balanced E2E differences between the two balanced cells (15.9 % vs 7.3 %) are comparable with run-to-run noise (one run each); do not read a ms-effect into them.

Event frames (`camera_b`) — detection latency (submit → analysed): agent ms0 4.7–7.0 s but only **1 of 3 episodes** analysed per camera; agent ms1 5.2–6.5 s mean, up to 7.4 s, **3 of 3**; balanced 4.6–6.1 s, 3 of 3. So with `motion_suspect` a short appearance event is analysed at the very next request boundary even in Agent mode, and without it two of three events were never looked at.

### Findings

* **Coding Agent is not slowed by any of the policies** (TG 80.3–81.9 tok/s, no cell below the 78 tok/s target). Agent mode keeps E2E within noise of solo; Balanced adds a boundary wait.
* **Agent mode does NOT meet the ≥ 30 % camera analysis target** (4–7 %) and its max observation gap is **124–128 s, i.e. 4–8 s over its own 120 s limit** — the overdue promotion fires only at a request boundary, and a coding turn (E2E p95 ≈ 8–9 s) can delay it (likely cause; not isolated by a separate experiment). Honest status: gap limit **exceeded slightly**, coverage target **FAIL**.
* **Balanced** triples coverage (10.7 % overall, 48–68 % of the frames the CPU lets through) and cuts the gap to 66–71 s, but this is **still more than twice its configured 30 s `max_gap`** and the E2E cost is +7…+16 % (one run each) — the ≤ 10 % target is not reliably met. The 30 s gap is unreachable because a boundary slot exists only between coding requests and is limited by `budget_frac`/`defer_p0_queue`.
* **Anti-starvation works in the sense that matters**: no source is starved indefinitely (every source was analysed in every cell, the worst gap ≈ 2 min); the queue stays bounded (max 2–3), pending per source ≤ 1, no stale frame was analysed, `expired`/`superseded` counts show the stale frames being discarded rather than accumulated. No hidden failures: `unresolved = 0`; all drops are in the counters.
* **Normal patrol vs suspected event**: normal static frames are mostly skipped by the CPU filter (33–40 % in Agent, 78–83 % in Balanced) or superseded; event frames are promoted (suspect) and analysed within ≈ 5–7 s of submission in every cell where `motion_suspect` is on or the mode is Balanced.
* **Long coding requests cause the overshoot** — a continuous agent keeps the backend busy nearly 100 % of the time; with a non-preemptive scheduler the only way to bound the gap is to give up part of the agent's time (Balanced). This is the unavoidable trade-off on a single NP=1 slot and is carried into O10.

### Incident (not a scheduler fault)

`balanced_ms1`: one whole coding session (6 turns) failed correctness — turn 1 answered `CODE 482917` (a hallucinated number instead of the secret) and then refused in every later turn ("I cannot provide the secret code…"). The turn-1 prompt was identical to the passing sessions and the same Qwen4 behaviour class as the 14 wrong answers recorded in O1 (see O1 §wrong-answer analysis). It is counted as a failure in the table (71/77) and is not excluded. Leak scan: 0.

## 3. Decision

* `motion_suspect: true` is adopted in **both** final configs: it raised event coverage in Agent mode from 1/3 to 3/3 with no measurable agent cost (E2E +4.7 % vs +6.1 %, TG 80.6 vs 81.9, both noise).
* Agent Priority stays the default; Balanced is the optional profile. Neither reaches the combined target (coverage ≥ 30 % **and** E2E ≤ +10 % **and** gap limits) under a continuously busy agent — to be marked FAIL/PARTIAL in O10.

## 4. Test status

| Item | Status |
|---|---|
| Latest-frame-wins, TTL, per-source limit, bounded queue | PASS (live + unit) |
| Adaptive sampling hint | implemented; client use NOT TESTED with a real MCP |
| Overdue / suspect promotion | PASS (live counters, unit tests) |
| Max observation gap within configured limit | **FAIL** (Agent +4…8 s over 120 s; Balanced 66–71 s vs 30 s) |
| Camera coverage ≥ 30 % under continuous coding | **FAIL** (Agent 4–7 %; Balanced 10.7 %) |
| Normal-patrol vs suspected-event handling | PASS (SIMULATED) |
| Real cameras | BLOCKED |
| Repeats | single run per cell (the O1/O2 matrices give the repeat evidence for the underlying modes) |
