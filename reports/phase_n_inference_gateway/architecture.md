# Architecture — Phase N Unified Inference Gateway (AI-06)

```
                         loopback (127.0.0.1) by default — LAN/ZeroTier is a separate, explicit decision
 OpenCode (coding_agent) ─┐
 WebUI / scripts (interactive_vision) ─┤
 Camera MCP (camera) ─────┼─►  Inference Gateway :8088  ─►  Scheduler  ─►  Backend registry ─►  unified llama-server :8091 ─► GPU0/1/2
 Printer MCP (printer) ───┤   FastAPI + asyncio + httpx      (priority      (ai06-unified)      ONE Qwen4-35B-A3B UD-Q4_K_M
 Batch video jobs (batch) ┤   auth · budgets · sessions      queue, slots,   [future: ai08-…]   + mmproj-F16 (vision/video)
 Admin / dashboard ───────┘   metrics · dashboard           admission)                          MTP-2 · 128K f16 KV · layer split
                                       ▲
                       GPU Resource Manager (NVML → nvidia-smi fallback): health, VRAM headroom, thermal, OOM, Xid → admission control
```

## Components (package `inference_gateway/`)

| Module | Responsibility |
|---|---|
| `app.py` | HTTP surface: OpenAI-compatible endpoints, frame ingestion, management API, dashboard route; request shaping; SSE streaming with cancel propagation |
| `config.py` | defaults + `configs/gateway.yaml` + `configs/gateway_clients.yaml`; client classes, budgets, kind→priority map (server-side only) |
| `scheduler.py` | non-preemptive priority queue (P0–P3), FIFO within priority, aging/starvation protection, grace period for interactive work, per-client rpm/queue limits, TTL / max-exec / duplicate / supersede handling, slot accounting, cancel-and-confirm (backend `/slots` must report idle before the slot is released) |
| `backend.py` | backend registry: health, capabilities, slots (`total_slots` from `/props`), KV-pool-aware admission, routing interface (single backend today) |
| `resource_manager.py` + `gpu_monitor.py` | NVML telemetry, thermal / low-VRAM / OOM / Xid conditions, `admit(priority)` that pauses background work under abnormal load; never changes power limits or resets GPUs |
| `session_manager.py` | client/session/request ids, per-class token budgets, stateless vs stateful sessions (stateless classes send `cache_prompt:false`; slot-addressing fields such as `id_slot` are stripped), input/visual/output token estimate |
| `vision_scheduler.py` | camera/printer policy: motion gate, latest-frame-wins, TTL, anomaly confirmation → P1 `notify_only` event |
| `metrics.py` | in-memory + SQLite history, Prometheus exposition |
| `dashboard/index.html` | single-file dashboard (no build step) |

## Request life-cycle
1. Authenticate (SHA-256 hash lookup, constant-time compare) → client class.
2. Validate and shape the body; reject bad input with 400/422. Estimate input + visual tokens (≈ 2040 per 1080p image, ≈ 950 per 720p frame) and check `input + max_tokens ≤ class budget`.
3. Priority is derived from the class and the permitted `kind`; a client can never raise its own priority.
4. Admission: resource conditions, rpm, per-client queue limit, global queue limit (64, +16 reserved for P0), KV-pool admission when `np>1`.
5. Scheduler picks the next task when a backend slot is free (highest effective priority, then FIFO). Background work (P2/P3) is held while P0 is active or within the 20 s grace period, until the 300 s starvation threshold.
6. The runner forwards the request to llama-server and streams back unchanged. On client disconnect / cancel / timeout the upstream HTTP request is closed and the slot is released only after the backend shows idle.
7. Result and timings are recorded (no prompt, image or key content).

## Why one backend slot (np=1) by default
Measured in N6 / N9: with `-np 2/4` the aggregate throughput rises 22–50 %, but a coding request that overlaps another request loses 20–55 % TG because the GPUs are time-shared and per-slot KV is one shared pool. With `np=1` plus the priority queue the coding agent keeps its solo speed (−0 … −5 %). The scheduler is therefore the isolation mechanism; slot count is a tunable (`NP`, restart gateway after changing it).

## Multi-host extension (not deployed)
`backends:` in `configs/gateway.yaml` is a registry (id, url, key, capabilities, model, kv_pool_tokens). `BackendRegistry.select(task)` already filters by capability and health, and picks by load; adding `ai08-vision` with `capabilities: [vision, video]` and routing P2/P3 vision work there would need only configuration plus a routing rule. AI-08 was not touched in this phase.

## Security posture
* Loopback binding by default; backend key file `configs/api_key` is readable only by the gateway and the start script.
* Per-client keys, only hashes stored; auth-failure throttling (`too_many_auth_failures`).
* Remote media URLs are rejected (`remote_media_not_allowed`) to avoid SSRF; only data: URLs.
* Logs contain ids, timings, sizes and status codes only.
* Dashboard/admin API requires the admin key; runtime parameter changes are not persisted.
