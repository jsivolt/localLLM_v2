# Phase N9 — Mixed Workload & Stability Test

Test stack: one unified llama-server (127.0.0.1:8091, np=1, MTP-2, ctx 131072 f16, 3-GPU layer split, mmproj) behind the Gateway (127.0.0.1:8088). Production port 8090 was not running and was not touched. All numbers below come from real runs (`tools/n9_mixed.py`, `tools/n9_failure.py`; raw data `results/phase_n/n9_*.json`, 5 s telemetry in `n9_*_samples.json`, rows in `benchmark_results.csv`).

Workload model: a coding-agent client runs 6-turn conversations (each turn adds ~9K characters; reply must start with a per-conversation secret code → correctness + cross-session leak check), think-gap 3 s, `max_tokens` 200. Camera frames (1280×720) alternate between two different scenes so **every** frame passes the motion gate (worst case). Printer sequence: 6 good / 4 spaghetti frames.

## 1. Scenario results

### 1.1 Coding Agent impact (the ≤10 % target)

| Scenario (300 s unless noted) | Coding reqs | OK | TG tok/s | TTFT s | E2E s | E2E p95 s | Queue wait s | Verdict vs baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **A** 1 coding (baseline) | 40 | 39 | 82.7 | 2.74 | 4.62 | 8.83 | 0.00 | — |
| **C** 1 coding + camera @5 s | 40 | 40 | 81.8 | 2.71 | 4.53 | 7.97 | 0.00 | TG −1.0 %, E2E −1.8 % ✅ |
| **D** 1 coding + printer @15 s | 40 | 40 | 82.0 | 2.79 | 4.65 | 8.68 | 0.00 | TG −0.8 %, E2E +0.7 % ✅ |
| **C2** as C, `interactive_grace_s=2` | 29 | 29 | 82.7 | 5.48 | 7.35 | 10.63 | 2.65 | TG ±0, **E2E +59 %, 27 % fewer requests** ❌ (policy rejected) |
| **A2** 2 coding agents (baseline for E) | 60 | 60 | 82.0 / 79.0 | 5.3 | 7.29 / 7.12 | 14.9 / 10.8 | 2.07 / 2.14 | — |
| **E** (3600 s) 2 coding + 2 cameras + printer + video | 728 | 728 | 81.9 / 81.4 | 5.04 / 5.07 | 6.91 / 6.90 | 13.1 / 10.3 | 1.93 / 1.97 | vs A2: TG −0.1 % / +3.0 %, E2E −5.2 % / −3.1 % ✅ |
| **E_postfix** (930 s, after scheduler fix, §3) | 181 | 181 | 81.5 / 82.2 | 5.13 | 7.0 | — | 2.07 / 1.97 | ✅ |

The only latency a coding agent sees in E is the wait behind the *other* coding agent (np=1 serialises two agents, ~2 s); it is identical in A2 where no vision traffic exists. Camera/printer/video traffic added **no** measurable coding slowdown (non-preemptive scheduler + background hold).

Draft acceptance (MTP-2) 0.70–0.72 in all runs, same as the solo baseline.

### 1.2 Vision (Scenario B, 300 s, interactive vision loop + video every 60 s)
* Interactive vision (webui, P0): **85/85 correct** (OCR 21/21, single image 43/43, multi-image 21/21), TTFT 0.98 s, E2E 1.56 s, queue 0.
* Background video (P3): the single video was held behind the continuous P0 vision loop for 301 s (starvation threshold 300 s) and then completed (E2E 305 s). This is the intended protection of interactive work; video is an offline task.

### 1.3 Camera / printer frames under load

| Scenario | Frames submitted | Analysed | Correct | Dropped by policy | Max pending / source |
|---|---:|---:|---:|---|---:|
| Idle backend (N7 A, for reference) | 36 | 14 (22 motion-gated) | 14/14 | 0 | 1 |
| C (coding running) | 61 | **0** | – | 60 superseded + 1 expired | 1 |
| C2 (grace 2 s) | 61 | **30** | 30/30 | 30 superseded | 1 |
| D printer | 21 | 1 | 1/1 | 20 superseded | 1 |
| E 3600 s camera_front | 720 | **0** | – | 719 superseded + 1 expired | 1 |
| E camera_garage | 720 | **0** | – | 719 superseded + 1 expired | 1 |
| E printer | 240 | 1 | 1/1 | 239 superseded | 1 |

**Camera coverage gap (important, confirmed).** While a coding agent keeps the backend busy, patrol frames (P2) are held and then replaced by the next frame (latest-frame-wins) or expire (TTL 10 s). Stale frames never accumulate (the "no unbounded queue / stale frames cleaned" criteria are met), but the camera is effectively *not analysed* during continuous coding. C2 shows the trade-off: lowering the grace to 2 s lets frames in (30/30 analysed, all correct) at the cost of the Coding Agent (E2E +59 %, −27 % requests) – this violates the ≤10 % target, so the default stays at 20 s. Options for continuous camera coverage are listed in the N10 report (dedicated slot, AI-08, or a user-accepted grace value). Event confirmation (P1) can only trigger from analysed frames, so it needs the backend to be idle at least occasionally.

### 1.4 Resources (all scenarios)
| Metric | Result |
|---|---|
| Model instances | **1** (verified with `ps` after every phase; start script refuses a second Qwen4 process) |
| OOM / CUDA error / resource condition raised | **0 / 0 / none** (`resource_conditions_seen = {}`) |
| VRAM peak per GPU (E) | 10 295 / 8 555 / 10 293 MiB of 12 288; first-vs-last mean drift 0 / −2 / 0 MiB |
| Temperature max (E) | 65 / 66 / 66 °C; power max 117 / 111 / 115 W; mean total 236 W (2 coding) |
| Gateway RSS (E) | 95 → 106 MB over 60 min (+11 MB; not proven to be bounded – see limits) |
| Backend RSS / MemAvailable (E) | 14.0 → 14.8 GB / 51.1 → 50.9 GB |
| Backend unhealthy samples | 0 |
| Xid | none observed in the telemetry (`/api/gpu`); no kernel access needed (no dmesg privileges) |
| Cross-session leak scan | **0 leaks** in every scenario (all coding replies scanned for other agents' secret codes) |
| Gateway overhead (E, 1042 reqs) | p50 1.87 ms, p95 2.8 ms, p99 3.1 ms, max 20.1 ms (target ≤50 ms ✅) |
| Queue length max (E) | 5 (limit 64) |

### 1.5 Success rate
Coding requests across all N9 runs (A, C, C2, D, A2, E, E_postfix, starvation check): **1146 / 1147 = 99.9 %**. The single failure (A, turn 3) is an HTTP 200 whose text did not begin with the required `CODE <secret>` (model format slip, not a gateway error). Vision loop 85/85. Gateway/HTTP errors during normal load: 0 (`error_rate 0.0` in E).
Frames/videos that the policy dropped are reported separately (§1.3) and are *not* counted as successes.

## 2. Scenario F — failure recovery (test services only)
`tools/n9_failure.py`; the unified server on 8091 and the gateways on 8088 / 8089 are test instances. Production 8090 was not involved.

| # | Fault | Result | Evidence |
|---|---|---|---|
| F1 | Invalid input (12 cases) | ✅ | malformed JSON 400 `invalid_json`; missing/empty messages 400; bad role 400; oversize context 400 `context_length_exceeded` (~233 K tokens requested); no/wrong key 401; bad frame image 400 `invalid_image`; frame from coding client 403; non-admin on admin API 403; unknown task 404. Bad base64 *image inside chat* is rejected by llama-server and surfaced as 400 `upstream_error` (upstream message preserved). After all of them: backend idle, canary correct, `/health` 200 |
| F2 | Back-pressure (backend held busy by a 48 K-char request) | ✅ | (a) default rate limit: 3 accepted then 429 `rate_limit_exceeded` with `Retry-After: 2`; (b) per-client queue limit: 4 accepted then 429 `client_queue_limit` (`Retry-After: 3`); (c) global `max_queue=4`: 429 `queue_full` (`Retry-After: 5`); P0 coding request still admitted (+16 reserve) and returned 200; queue drained, params restored |
| F3 | Client disconnect (3 × non-stream during prefill, 3 × stream during prefill, 3 × stream during decode) | ✅ | 9/9: backend `/slots` idle within 1.02 s (prefill) / 0.26 s (decode); `cancel_confirmed` 9/9 (`confirm_ms` 57–964); gateway slot released only after confirmation; next request correct |
| F4 | Request timeout (test gateway :8089, P0 limit 6 s) | ✅ | non-stream: 504 `max_exec_exceeded` after 6.07 s; stream: terminated after 6.06 s (454 SSE events then `[DONE]`); backend idle immediately after both; canary correct |
| F5 | Gateway restart mid-stream | ✅ | in-flight stream completed or was closed (client view: ended normally, 312 events, because the request had finished before shutdown completed); backend idle 0.0 s after gateway stop; gateway restarted in 0.56 s; status healthy, queue 0, canary correct |
| F6 | llama-server graceful restart under load | ✅ | in-flight stream received an SSE error event (`503 server is shutting down`) after 2.0 s; new requests fail fast (502 `backend_unavailable`, 10 ms); `/health` turned 503 after 8.6 s (3 failed 3-s probes, hysteresis); new frame 503; server restart 9.2 s (page-cached model) + vision canary PASS; gateway recovered automatically; text and vision canary correct; exactly 1 server process |
| F7 | llama-server crash (`kill -9` mid-stream, a frame queued behind) | ✅ | client received `upstream connection failed` error event + `[DONE]` in 0.25 s; 502 fail-fast; `/health` 503 after 7.8 s; recovery as F6; exactly 1 server process; queued frame was held (TTL 120 s) and processed after recovery |
| F8 | OOM text from backend, backend-down, upstream error, stale | ✅ (fake backend) | 4 pytest cases passed. **A real GPU OOM was NOT induced** (it would risk the shared GPUs) → NOT TESTED on hardware |

Two defects were found by F2/F1 and fixed (§3). The first F2/F6/F7 attempts failed because of test-driver issues (frame client rate-limited by the previous test, health hysteresis not accounted for, canary token budget); the failed rows remain in `benchmark_results.csv` (`ok=0`) for traceability.

## 3. Defects found and fixed in this phase
1. **Starvation of background work under continuous P0 load (found by E).** `_held` kept P2/P3 tasks held whenever *any* P0 task was queued, so with two coding agents the background video expired after its 900 s TTL (4/4 expired in the 60-min run). Fix: background tasks older than `starvation_s` (P2) / `2×starvation_s` (P3) are released even while P0 is queued and are served next. Unit test added; live check (`starvation_s=10 s`, 150 s run): 4/4 videos served, queue wait 23.5 s, coding TG unchanged (81.5 / 79.7). Post-fix 15-min run at default settings: 2/2 videos served (mean queue wait 461 s), coding unaffected. The bound on interactive impact is the video's `max_exec_s` (180 s).
2. **`latest_wins` bypassed the per-client queue limit for new sources (found by F2).** A camera client could queue arbitrarily many distinct `source_id` frames (bounded only by the global queue). Now only a frame from a source that already has a queued frame bypasses the limit (it replaces it). Unit test added.
3. **Undecodable frame images were queued** and failed at the backend. Frames are now validated at the door (400 `invalid_image`). e2e test added.
The 60-minute run E was executed with the code **before** fix 1–3; fix 1 was re-verified live (above), fixes 2 and 3 by tests/F1/F2. Automated tests: 50 pass.

## 4. Acceptance targets
| Target | Result |
|---|---|
| No duplicate model loading | ✅ 1 process in every phase, including crash/restart |
| No OOM in normal mixed load | ✅ 0 |
| Errors / timeouts handled correctly | ✅ F1–F7 on live services; real GPU OOM NOT TESTED |
| No cross-session leakage | ✅ 0 leaks (and N5 21/21) |
| Task queue not growing without bound | ✅ max 5; ≤1 pending/source; per-client/global limits verified |
| Stale camera frames cleaned | ✅ superseded/expired, 0 unresolved |
| P0 not blocked by background | ✅ coding queue wait unchanged vs baseline |
| Success rate ≥99 % | ✅ 99.9 % (coding); vision loop 100 % |
| Gateway overhead ≤50 ms | ✅ p99 3.1 ms |
| Coding degradation ≤10 % | ✅ for the default policy (≤ 1–5 %); ❌ for grace=2 s (rejected) |
| ≥60 min stability | ✅ 3630 s, plus 930 s post-fix |

## 5. NOT TESTED / limits
* Real RTSP camera, real P1S footage; Qwen4 warp detection is unreliable (N7: 0/4).
* Real GPU OOM, Xid injection, power loss.
* Gateway RSS grew 95→106 MB in 60 min (task history capped at 3000 terminal tasks); a longer soak (≥ 8 h) was not run.
* np ≥ 2 under the mixed scenario E was not run (N6 already shows 20–55 % coding TG loss on overlap).
* systemd unit start/stop (units only pass `systemd-analyze verify`).
* The 60-min run used the pre-fix scheduler (see §3).
