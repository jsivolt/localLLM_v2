# Phase N3 — Priority Scheduler

## 1. Design (non-preemptive)
| Priority | Source (decided server-side by client class) |
|---|---|
| P0 | `coding_agent`, `interactive_vision`, `admin` (interactive) |
| P1 | camera / printer `event` (confirmed anomalies) |
| P2 | camera / printer `patrol` |
| P3 | `batch` / long video |

* Selection key = (aged priority, per-client recent-start count for fairness, creation time) → same priority is FIFO, clients are interleaved fairly.
* Aging lifts P2 by one level per 90 s and P3 per 180 s of waiting, never above P1 → no starvation, no P0 displacement.
* Background (P2/P3) is held while P0 is queued/running or finished < 20 s ago (`interactive_grace_s`), unless it has waited > 300 s.
* Limits: queue 64 (P0 may exceed by 16) → 429 + `Retry-After`; per-client token-bucket rpm and max queued; task TTL (stale → 408 `stale_task`); duplicate detection (409); `latest_wins` per `X-Source-Id`; max execution time for P2/P3 (cancels the backend call).
* Cancellation: queued tasks are removed instantly; running tasks cancel the httpx call and the scheduler slot is released **only after `/slots` shows the backend idle** (≤ 10 s), the evidence is stored per task (`cancel_confirmation`).
* Slots = number of backend slots (np); the same code handles np = 1/2/4.

## 2. Unit tests (`test_scheduler.py`) — 15/15 pass (3 consecutive runs)
Ordering/FIFO, non-preemption, background hold, aging, starvation, queue full / rate limit / per-client limit, TTL, duplicates / latest-wins, max-exec, cancel with backend confirmation, fairness, manual pause, 2 slots.
Bug found and fixed by these tests: Python 3.10 `asyncio.wait_for` can swallow task cancellation (made `Scheduler.stop()` hang) → replaced by `asyncio.wait`.

## 3. Live verification on the real unified llama-server (np=1) — `tools/n3_live.py`
### 3.1 Does cancellation really stop GPU computation? — YES
Generation of up to 3000 tokens was cancelled mid-stream. "Backend busy" is read from llama-server `/slots` (`is_processing`).

| Case (3 reps each) | Backend busy at cancel | Backend idle after | Gateway slot released |
|---|---|---:|---:|
| Stream client disconnect | 1 → 0 | 68–70 ms | 71–75 ms |
| Non-stream client timeout/disconnect | 1 → 0 | 0.52–0.54 s (disconnect poll every 0.5 s) | confirmed 56 / 536 / 530 ms |
| `POST /api/tasks/{id}/cancel` | 1 → 0 | 65–69 ms (call returns after confirmation) | 57–59 ms confirm; stream ended with an error event |

All 9 cancels: `backend_confirmed_idle = true`, `busy_slots_after = 0`. The scheduler slot is therefore never released while the GPU is still generating. Data: `results/phase_n/n3_live_cancel.json`; priority data in `n3_live_priority.json`.

### 3.2 Priority and non-preemption (real backend, 1 slot)
A running Coding request (6.8 s, 700 tokens) was **not interrupted**. While it ran, 4 requests were queued in the order patrol(P2), coding2(P0), event(P1), batch(P3). Observed start order: **blocker → coding2 (P0) → event (P1) → patrol (P2) → batch (P3)** (expected). The patrol frame had TTL 10 s and was dropped (408 `stale_task`) after 10.3 s instead of being processed late (designed behaviour: no stale frame accumulation). The batch started only after the 20 s interactive grace (offset 27.9 s).

### 3.3 Hold / event bypass
Patrol submitted right after a Coding request: 408 after 10.7 s (TTL 10 s < 20 s grace) → camera patrol is deferred and stale frames are dropped while the Coding Agent is active. A P1 event submitted right after Coding: queue wait 0.0 s, HTTP 200 → anomaly events are never held.

### 3.4 Does a camera request destroy the Coding Agent's cached context? (np=1, `--cache-ram 8192`) — `tools/n3_cache_evict.py`
Coding prompt 30,061 tokens (real project reports), 3 repetitions:

| Step | TTFT (median) | prompt tokens evaluated | tokens from cache |
|---|---:|---:|---:|
| cold prefill (rep 1) | 13.50 s (2240 tok/s) | 30,061 | 13 |
| warm follow-up | 0.22 s | 20 | 30,054 |
| camera event snapshot (1280×720) | 1.56 s | 914 | 0 |
| **follow-up after camera snapshot** | **0.50 s** | **20** | **30,054** |
| warm again | 0.22 s | 20 | 30,054 |

Without `--cache-ram` the follow-up would re-prefill ≈ 13.5 s; with it the cost of a camera interruption is **+0.28 s** (host-RAM prompt-cache restore) at 30K. Behaviour at ~128K is measured in N6/N9. Data: `results/phase_n/n3_cache_evict_np1.json`.

## 4. Limitations
* Non-preemptive by design: a P0 request waits for the running P3 request (bounded by the P2/P3 max execution time: 60 s for P2, 180 s for P3) — measured in N9.
* Non-stream disconnect detection is polled every 0.5 s.
