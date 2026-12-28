# Phase N2 — Inference Gateway

Host AI-06 · model Qwen4-35B-A3B UD-Q4_K_M (single instance) · Gateway loopback `127.0.0.1:8088` → unified llama-server `127.0.0.1:8091`.

## 1. Implementation
Python 3.10 · FastAPI 0.162.5 · Uvicorn 0.54 · asyncio · httpx 0.29 · Pydantic 2 · NVML (nvidia-ml-py) · prometheus-client. The Gateway never loads a model; it only forwards to the backend registry.

| Module (`inference_gateway/`) | Role |
|---|---|
| `app.py` | FastAPI app, OpenAI-compatible endpoints, SSE pass-through, admin/status endpoints, frames endpoint |
| `config.py` / `schemas.py` | YAML config, per-class budgets and limits, error type |
| `scheduler.py` | Priority scheduler (N3) |
| `backend.py` | httpx client, backend registry + `select()` routing hook (capability / health / free slot / load) for the future AI-08 |
| `gpu_monitor.py`, `resource_manager.py` | N4 |
| `session_manager.py` | N5 |
| `vision_scheduler.py` | N7 |
| `metrics.py` | Prometheus + SQLite history |
| `dashboard/index.html` | N8 |

## 2. Endpoints
OpenAI: `GET /health` (open), `GET /v1/models`, `POST /v1/chat/completions` (text, image, video, tools, JSON schema, SSE).
Management: `GET /api/status`, `/api/queue`, `/api/metrics`, `/api/gpu`, `/api/tasks/{id}`, `POST /api/tasks/{id}/cancel`; plus `/api/history`, `/metrics` (Prometheus), `/api/events`, `/api/sessions`, `POST /api/vision/frames`, admin endpoints and `/dashboard`. Full list: `api_reference.md`.

## 3. Security / privacy behaviour (verified by e2e tests)
* Bearer API key per client; only sha256 hashes are stored in `configs/gateway_clients.yaml` (mode 600); `hmac.compare_digest`; failed-auth throttle (20/60 s/IP).
* Keys, prompts, image and video bytes are never logged (test `log secrecy` greps the log after requests containing a marker prompt and key).
* Remote `http(s)` image/video URLs are rejected (only `data:` URLs) → no SSRF.
* Client fields `id_slot`, `slot_id`, `lora`, `cache_reuse_slot` are stripped.
* Priority is a server-side property of the client class; `X-Task-Kind` can only select kinds the class permits (otherwise 403); any priority header is ignored.
* Upstream errors are preserved and normalised to OpenAI `{"error":{type,code,message,upstream,upstream_status}}`; backend connection failure → 502/504; unhealthy → 503.
* Timeouts: configurable per class; client disconnect and the cancel API propagate to the backend (N3 verifies the backend really stops).

## 4. Results (real runs)
### 4.1 Functional suite through the Gateway (client `opencode`)
`tools/n_functional.py --gw-client opencode` → **11 / 11 PASS** (`results/phase_n/n2_functional_gateway.json`): text, coding, single image, multi image, native video, JSON schema, streaming, tool calling, image+tool calling, MTP stats, long context.

### 4.2 Gateway overhead (200 alternating direct/gateway requests each, `max_tokens=1`, same prompt)
| Mode | Direct median | Via Gateway median | Added median | Added p95 | Added p99 | Internal (`X-Gateway-Overhead-Ms`) median |
|---|---:|---:|---:|---:|---:|---:|
| non-stream | 93.7 ms | 97.9 ms | **+4.14 ms** | 9.45 ms | 14.4 ms | 0.7 ms |
| stream (TTFT) | 102.3 ms | 103.0 ms | **+0.47 ms** | 3.15 ms | 6.95 ms | 0.7 ms |

Target ≤ 50 ms (excluding queueing and inference): **met** (p99 14.4 ms). Data: `results/phase_n/n2_overhead.json`.

### 4.3 Automated tests
`inference_gateway/tests/test_gateway_e2e.py` against `fake_backend.py` (no GPU): **21 / 21 pass** — auth, priority-promotion blocked, validation, budgets, upstream error normalisation, streaming, stream and non-stream disconnect cancel, cancel API and ownership, end-to-end priority order, queue-full 429, session/task isolation, log secrecy, admin endpoints, background pause/resume, vision frame gate/confirmation/latest-wins/TTL, OOM pause, backend down/recover.

## 5. Deviations / notes
* Coding Agent output cap is 16384 (default 4096) rather than 4096 hard, to stay compatible with the existing OpenCode output limit of 16384; default max output follows the Phase N spec.
* The SSE parser is byte-safe; one unexplained SSE decode error seen earlier in N1 never recurred.

## 6. System changes and rollback
pip `--user` packages (fastapi, uvicorn[standard], httpx, pydantic, nvidia-ml-py, prometheus-client, pytest, pytest-asyncio) → `pip uninstall` them. New files only under `inference_gateway/`, `configs/gateway*.yaml|json`, `scripts/*gateway*`, `tools/`, `results/phase_n/`. No existing config or production script modified.
