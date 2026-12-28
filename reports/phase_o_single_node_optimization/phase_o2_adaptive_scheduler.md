# Phase O2 — Adaptive Resource Scheduler

Status: **implemented and tested (PASS for function); coverage/latency targets only partly met — see §6.** NP=1, no preemption, no model reload. Code: `inference_gateway/scheduler.py`, `config.py`, `app.py`, `schemas.py`; tests `inference_gateway/tests/test_modes.py` (9 tests, all pass; the complete Gateway suite is 66 tests, all pass).

## 1. What was built

The Phase N scheduler held *every* background (P2/P3) task while any P0 work was running, queued or had finished less than `interactive_grace_s` ago. O1 showed that this is a cliff (grace ≥ 5 s ⇒ 0 % camera coverage under continuous coding). Phase O adds **boundary slots**: decisions taken only when the slot is free (between requests, never during one), in which a background *frame* may be picked ahead of queued P0 work under explicit conditions.

A frame (a task with a `source`, priority ≥ 1, not an `#event` task) can be promoted at a boundary for one of two reasons:

| Reason | Condition |
|---|---|
| `suspect` | the CPU pre-processor flagged the frame (Phase O3: large scene change, persistent small change; optionally any motion) **and** `now − last suspect promotion of this source ≥ suspect_cooldown_s`. Exempt from the budget, but bounded by the cooldown. |
| `overdue` | priority P2+ **and** the source's last *completed analysis* is older than `max_gap_s` **and** P0 queue length ≤ `defer_p0_queue` **and** the oldest queued P0 request has waited ≤ `p0_wait_cap_s` **and** the vision budget (`budget_frac × budget_window_s` seconds of execution in the window) is not exhausted |

Promotion is never applied while background work is paused for GPU health (thermal / low VRAM / backend unhealthy / Xid / OOM), never to an expired (TTL) frame (expiry runs before every pick, so stale frames are never sent), and never preempts a running request. Picking order among queued work: suspect, starved (`starvation_s`), overdue (largest gap first), then the normal (effective-priority, FIFO) order.

`Task.suspect` comes from the CPU pre-filter, **not** from an LLM answer, so an anomaly can raise a frame's priority before the model has ever analysed it (O4 requirement).

### Modes (all selectable by configuration)

| Parameter | **agent** (default) | **balanced** | **vision** |
|---|---|---|---|
| grace override | none (uses `interactive_grace_s`, 20 s) | none | 0 s |
| `max_gap_s` | 120 | 30 | 10 |
| `budget_frac` / `budget_window_s` | 5 % / 120 s | 20 % / 120 s | 50 % / 60 s |
| `defer_p0_queue` | 8 | 2 | 64 |
| `p0_wait_cap_s` | 8 | 8 | 60 |
| `suspect_promote` / cooldown | on / 30 s | on / 15 s | on / 5 s |

Switching: (1) `scheduler.mode` in the Gateway YAML (`configs/gateway_o_agent.yaml`, `configs/gateway_o_balanced.yaml`), (2) `PATCH /api/admin/params {"mode": "balanced"}` (admin client; also `mode_params` to tune one mode), (3) the dashboard's mode selector. Mode changes are applied at the next scheduling decision; no restart. `/api/status` shows the mode, the effective grace and the vision-budget use.

## 2. Test method

Live runs through the real Gateway → real llama-server (same stack and workload as O1: one coding agent with 3 s think-time, 5 s camera frames, 15 s printer frames, interactive-vision loop), 300 s per cell, **one run per cell** (repeats were not done for O2 — differences below ≈ 5 % in E2E are within the ±3–5 % noise measured in O1). Two frame scenes, both **simulated**: `alternate` (every frame changes) and `patrol` (static scene with a 3-frame event every 36 frames). The CPU pre-filter (Phase O3) is enabled in all of them. Reference coding E2E (no background): 4.50 s (O1) / 4.54 s (S1 re-run on the Phase O code: 40/40, TG 79.4).

## 3. Results

"E2E Δ" is relative to 4.50 s. "Rate" = analysed / submitted; "cand." = analysed / (submitted − skipped by the CPU filter). Gap = longest period without a completed analysis of a source within the 300 s window.

| Cell | Coding OK | TG tok/s | E2E mean s | E2E Δ | E2E p95 s | E2E p99 s | Frames sub / CPU-skipped / analysed | Rate | Cand. | Max gap s (cameras / printer) | Overdue / suspect promotions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 agent (control) | 40/40 | 79.4 | 4.54 | +1 % | 8.84 | 9.11 | – | – | – | – | – |
| S4 agent, patrol | 40/40 | 79.6 | 4.53 | +1 % | 8.30 | 8.60 | 122 / 42 / 4 | 3.3 % | 5.0 % | 125 / 128 | 4 / 0 |
| S4 agent, alternate | 41/41 | 79.5 | 4.36 | −3 % | 8.34 | 13.14 | 122 / 30 / 5 | 4.1 % | 5.4 % | 124 / 124 | 4 / 1 |
| S5 agent, patrol (cam+printer) | 40/40 | 80.8 | 4.54 | +1 % | 8.27 | 8.64 | 80 / 31 / 5 | 6.2 % | 10.2 % | 125 / 125 | 4 / 0 |
| S4 balanced, patrol | 37/37 | 81.3 | 5.18 | **+15 %** | 9.31 | 14.34 | 122 / 103 / 12 | 9.8 % | 63 % | 69 / 66 | 10 / 2 |
| S4 balanced, alternate | 38/38 | 81.3 | 5.00 | **+11 %** | 9.07 | 11.11 | 122 / 57 / 21 | 17.2 % | 32 % | 69 / 67 | 12 / 9 |
| S5 balanced, patrol | 37/37 | 81.5 | 5.11 | **+14 %** | 8.61 | 12.95 | 82 / 53 / 15 | 18.3 % | 52 % | 68 / 39 | 14 / 1 |
| S4 balanced, grace 0, patrol | 38/38 | 81.8 | 4.94 | +10 % | 10.04 | 13.49 | 122 / 102 / 16 | 13.1 % | 80 % | 64 / 62 | 3 / 1 |
| S4 vision, patrol | 37/37 | 81.4 | 5.19 | +15 % | 11.11 | 13.30 | 122 / 102 / 16 | 13.1 % | 80 % | 66 / 68 | 4 / 3 |
| S4 vision, alternate | 30/30 | 81.1 | 7.19 | **+60 %** | 11.67 | 12.27 | 122 / 69 / 48 | 39.3 % | 91 % | 17 / 20 | 6 / 12 |
| S6 agent + interactive vision | **31/37** | 82.0 | 5.27 | +17 % | 7.79 | 8.83 | vision 45/45 OK, 4.76 s | | | | |
| S6 balanced + interactive vision | 37/37 | 81.6 | 5.14 | +14 % | 8.09 | 10.28 | vision 42/42 OK, 5.18 s | | | | |

Promotion counts are per-cell deltas of the Gateway's cumulative counters. Zero failed, cancelled or rejected tasks in every cell. VRAM peak 10.3 GB on the fullest GPU, no growth.

The S6 agent cell's 6 wrong turns are one whole session answering `CODE 243902` (the secret's digits without the `SC-agent1-` prefix, see O1 §7): a format variance of the model, same signature as in O1, not a scheduling effect (S6 has no background work).

## 4. Findings

1. **Agent mode protects the agent completely** (E2E within ±3 % of the reference, TG 79–81) **and turns "no coverage" into a bounded gap**: ≈ 4 promotions per 300 s, each camera is analysed about every 120 s (max gap 124–128 s, i.e. `max_gap_s` plus the running request that had to finish first). Coverage stays low (3–6 % of submitted frames, 5–10 % of CPU-passed frames).
2. **Balanced mode gives 10–18 % raw coverage (32–63 % of the frames that pass the CPU filter) and 66–69 s max gaps, at +10…+15 % coding E2E.** That is **above the ≤ 10 % target** (the noise band is ±5 %). The configured `max_gap_s` of 30 s was **not achieved** (68 s observed): while the agent is generating, a boundary slot cannot occur at all, and the 20 % budget + `defer_p0_queue 2` limit how often it can occur between requests.
3. **Vision mode** shortens the gap to 17–20 s under the always-changing scene at a **+60 % agent E2E** cost; it is a temporary-monitoring mode only (not the default).
4. TG of the coding requests is never reduced (80–82 tok/s in all cells). The cost of background vision is purely **delay before a coding request starts** (≤ one vision job ≈ 2.5–3 s, non-preemptive) — visible as queue-wait 0.2–0.7 s mean in Agent/Balanced and 2.3 s in Vision mode.
5. Tail: p99 coding E2E reaches 13–14 s in some Balanced/Agent cells vs 8.6–9.1 s in the control, because a coding request can sit behind a vision job *and* a previous coding request.
6. Mode switching worked live between cells via `PATCH /api/admin/params` (the per-mode result differences above are the evidence); the unit tests cover the Phase N hold behaviour, boundary promotion without preemption, gap and budget limits, stale-frame expiry, the P0 wait cap, suspect cooldown, grace per mode and source-gap tracking (the GPU-health pause and server-side priority rules are covered by the Phase N suites, which still pass).

## 5. Safety properties (`test_modes.py` + the Phase N suites)

* No preemption: a running coding request is never interrupted by promotion.
* Promotion needs a *source* and priority ≥ 1; a P0 client cannot be demoted and no client can raise its own priority (priority remains a server-side class → kind mapping).
* Bounded: ≤ 1 pending frame per source (Latest-Frame-Wins), TTL expiry before pick, `max_queue 64`, per-source suspect cooldown, window budget.
* Stale frames are never sent to the model (expired before dispatch).

## 6. Acceptance mapping

| Criterion | Agent | Balanced |
|---|---|---|
| Coding E2E increase ≤ 10 % | **PASS** (+1 %…−3 %) | **FAIL** (+10…+15 %; the +10 % cell is on the limit) |
| Camera analysis ≥ 30 % of submitted frames | **FAIL** (3–6 %) | **FAIL** raw (10–18 %); 32–63 % of CPU-passed frames — a different metric, reported separately |
| Max observation gap bounded | PASS (≈ 125 s ≤ 120 s + one request) | PASS (≈ 68 s, but the 30 s target is not met) |
| NP=1, non-preemptive | PASS | PASS |

Conclusion: the two targets cannot both be met with NP=1 in these tests. **Agent Priority stays the default; Balanced is offered as the optional trade-off** (≈ 12 % slower agent requests for ≈ 2× tighter observation gaps). Real agents idle during tool calls, which this fixed 3 s think-time pattern does not model; real-world numbers may differ (NOT TESTED).
