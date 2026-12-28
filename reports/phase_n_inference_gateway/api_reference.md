# Inference Gateway — API Reference (Phase N)

Base URL (test deployment): `http://127.0.0.1:8088` (loopback only). Backend (not for clients): `http://127.0.0.1:8091`.
All endpoints except `GET /health` require `Authorization: Bearer <client key>` (or `x-api-key`). Keys are per client (`configs/gateway_client_keys.json`, mode 600); only SHA-256 hashes are stored in `configs/gateway_clients.yaml`. Keys, prompts, images and videos are never logged.

## 1. OpenAI-compatible

| Method / path | Notes |
|---|---|
| `GET /health` | no auth. `200 {"status":"ok"}`; `503 backend_unavailable` if no backend is healthy |
| `GET /v1/models` | model list from the backend registry (`qwen4-35b-a3b`) |
| `POST /v1/chat/completions` | OpenAI request/response passed through unchanged (stream / non-stream SSE, `tools`, `tool_choice`, `response_format` JSON schema, `image_url` data: URLs, `video_url` / `input_video` parts as supported by llama-server, `chat_template_kwargs`) |

Optional request headers on `/v1/chat/completions`:

| Header | Meaning |
|---|---|
| `X-Session-Id` | session id; stateless classes (camera, printer, batch) always get an ephemeral session |
| `X-Request-Id` | echoed back; can be used with `/api/tasks/{id}` |
| `X-Task-Kind` | selects a kind **only if the client's class permits it** (otherwise `403 kind_not_permitted`); priority is decided server-side |
| `X-Source-Id` | camera/printer source for latest-frame-wins supersession |

Response headers: `X-Task-Id`, `X-Request-Id`, `X-Priority` (P0..P3), `X-Session-Id`, `X-Gateway-Overhead-Ms`, `X-Gateway-Queue-Ms`, `X-Gateway-Max-Tokens-Clamped` (when `max_tokens` was lowered to the class cap).

### Error format (OpenAI style)
```json
{"error": {"message": "...", "type": "...", "code": "queue_full"}}
```
| HTTP | code | cause |
|---:|---|---|
| 400 | `invalid_json`, `invalid_request_error`, `context_length_exceeded`, `invalid_image`, `invalid_session_id`, `remote_media_not_allowed` | bad body / input + visual tokens + output exceeds the class budget |
| 401 | `invalid_api_key` | missing or unknown key |
| 403 | `class_not_permitted`, `kind_not_permitted`, `admin_required` | policy |
| 404 | `task_not_found`, `unknown_client` | |
| 408 | `stale_task` | task TTL expired while queued |
| 409 | `duplicate_task`, `superseded` | identical image already queued/running; replaced by a newer frame from the same source |
| 413 | `payload_too_large` | body over `server.max_body_mb` |
| 422 | `invalid_request_error` | schema validation (gateway endpoints) |
| 429 | `queue_full`, `rate_limit_exceeded`, `client_queue_limit`, `too_many_auth_failures` | back-pressure; carries `Retry-After` |
| 502 | `backend_unavailable` | llama-server unreachable / crashed |
| 503 | `background_paused`, resource-manager reason | background work paused by the Resource Manager or an admin |
| 504 | `backend_timeout`, `max_exec_exceeded` | upstream timeout / per-priority execution limit |

Upstream error text is preserved in `message`.

## 2. Vision frames (camera / printer clients)

`POST /api/vision/frames` — body (`FrameRequest`):
```json
{"source_id":"camera_front","image":"<base64 or data: URL, JPEG/PNG>","kind":"patrol|event","prompt":null,"max_tokens":null,"force":false,"ttl_s":null}
```
* `202 {"status":"queued","task_id":...,"priority":"P2","ttl_s":10,...}` — analysed.
* `200 {"status":"skipped","reason":"no_motion",...}` — motion gate (camera class only; 64×36 thumbnail diff ≥ 0.02 or 60 s forced refresh).
* `429` queue/rate limited, `409` duplicate, `503 background_paused`, `403` wrong client class.
* The result is read with `GET /api/tasks/{task_id}` → `meta.result` (JSON object matching the camera/printer schema). Superseded or expired frames end in state `superseded` / `expired`.
* Two (camera) / three (printer) consecutive anomalous results raise one P1 `notify_only` event, then a 60 s cooldown.

`GET /api/events` — recent vision events (own events; admin sees all + per-source state). The gateway never controls cameras or printers.

## 3. Management

| Endpoint | Auth | Purpose |
|---|---|---|
| `GET /api/status` | any | backends, queue/running counts, resources, vision stats |
| `GET /api/queue` | any (own tasks) / admin (all) | queued + running tasks with priority, age, state |
| `GET /api/metrics?window_s=300` | any | request/latency/TG summary, gateway overhead p50/p95/p99, cancel confirmations |
| `GET /metrics`, `/api/metrics/prometheus` | any | Prometheus text format |
| `GET /api/gpu` | any | per-GPU NVML telemetry (util, VRAM, temp, power, clock, PCIe, processes, Xid) |
| `GET /api/history?minutes=60` | any | 5 s samples from the SQLite history (kept `keep_hours`) |
| `GET /api/tasks/{task_id}` | owner / admin | task state, timings, result meta (task id or request id) |
| `POST /api/tasks/{task_id}/cancel` | owner / admin | cancels; waits (≤ `cancel_confirm_s`+5) until the backend is confirmed idle; response contains `backend_stop` |
| `GET /api/sessions`, `DELETE /api/sessions/{sid}` | owner / admin | session lifecycle |
| `POST /api/admin/background/{pause\|resume}` | admin | pause drops queued P2/P3 and rejects new background work |
| `PATCH /api/admin/params` | admin | runtime-only: `max_queue`, `interactive_grace_s`, `starvation_s`, `aging_p2_s`, `aging_p3_s`, `client_rpm{}`, `client_max_queued{}` (never persisted, never touches hardware) |
| `GET /api/config` | admin | live configuration (key hashes removed) |
| `GET /dashboard` | browser, key entered in the page | N8 dashboard |

## 4. Client classes and budgets

| Class | Priority (kinds) | Context budget | Default / max output | rpm | max queued |
|---|---|---:|---:|---:|---:|
| coding_agent | P0 | 131072 | 4096 / 16384 | 600 | 8 |
| interactive_vision | P0 | 32768 | 512 / 2048 | 120 | 8 |
| camera | P1 event, P2 patrol | 8192 | 256 / 512 | 30 | 4 |
| printer | P1 event, P2 patrol | 8192 | 256 / 512 | 12 | 4 |
| batch | P3 batch/video | 65536 | 1024 / 2048 | 12 | 4 |
| admin | P0 | 131072 | 1024 / 16384 | 120 | 8 |

Budgets are request budgets (input + visual tokens + output), not separate KV allocations.
