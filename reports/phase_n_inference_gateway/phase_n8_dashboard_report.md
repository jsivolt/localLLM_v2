# Phase N8 — Unified Monitoring Dashboard

URL: `http://127.0.0.1:8088/dashboard` (loopback, same listener as the Gateway). One static HTML file, `inference_gateway/dashboard/index.html`, no external libraries, no CDN, no build step.

## 1. What it shows (all from authenticated Gateway APIs)

| Requirement | Where it comes from |
|---|---|
| Backend status | `/api/status` → `backends[].healthy`, slots, context per slot |
| Active / pending requests | `/api/queue` (running + queued tables), scheduler counters |
| Current task type and priority | task table: task id, client, Pn, type, state, wait s, exec s, estimated tokens |
| GPU utilisation, per-GPU VRAM, temperature, power, SM clock, PCIe RX/TX and Gen/width | `/api/gpu` (NVML) |
| Requests per minute, text/vision counts, average latency, TG speed, error rate | `/api/metrics` |
| Gateway overhead p50 / p99 | `/api/metrics` → `gateway_overhead_ms` |
| Resource conditions (low VRAM, thermal, OOM, Xid) and background pause state | `/api/status` → `resources` |
| Vision sources and recent events | `/api/status` → `vision`, `/api/events` |
| History (60 min): queue, running, req/min, TG, per-GPU utilisation, max temperature, total power | `/api/history?minutes=60` (SQLite, `results/phase_n/gateway_history.sqlite`) |

## 2. Controls

| Control | API | Effect |
|---|---|---|
| Cancel a task (queued or running) | `POST /api/tasks/{id}/cancel` | scheduler cancels; for a running task the slot is freed only after the backend is confirmed idle |
| Pause / resume background tasks | `POST /api/admin/background/{pause,resume}` | pause also cancels queued P2/P3 work and makes new background frames fail with 503 `background_paused` |
| Adjust scheduling parameters (max queue, interactive grace, starvation limit, P2/P3 aging, per-client rpm) | `PATCH /api/admin/params` | runtime only; never written to disk, not applied to hardware or to the start-up configuration |

The Dashboard has no control that touches a GPU, the llama-server process, a service file or a camera/printer.

## 3. Security

- The key is typed into the page and kept in `sessionStorage` (this tab only); "Forget" removes it. Nothing is stored in the HTML or in cookies.
- Every data call is sent with `Authorization: Bearer …`. The HTML itself is public (it contains no data and no keys). Admin controls and `/api/config` require the admin client; other clients get 403.
- The page is built with `textContent` / DOM nodes only (no `innerHTML`), so task or client strings from the API cannot inject script. Served with `Content-Security-Policy: default-src 'self' 'unsafe-inline'; connect-src 'self'` and `Cache-Control: no-store`.
- Bound to 127.0.0.1 by default; no public exposure.

## 4. Verification (real Gateway, real backend; headless DOM test with jsdom)

| Test | Result |
|---|---|
| JavaScript syntax check (`node --check`) | PASS |
| Page loads, no JS error; backend pill healthy, 3 GPU rows, task table, 13 parameter inputs | PASS |
| Pause button | PASS — pill "background PAUSED", message "background paused = manual"; a camera frame sent while paused was rejected with 503 `background_paused` |
| Resume button | PASS — pill "background running" |
| Queued camera task (held behind a running Coding Agent request) appears in the table | PASS — `P2 camera queued (held)` |
| Cancel button on that task | PASS — message "cancel …: cancelled"; `/api/tasks/{id}` shows `state=cancelled`, `cancel_reason=admin` |
| Parameter apply (max queue 64 → 60) | PASS — "applied: 1 change(s)"; `/api/config` shows 60; restored to 64 afterwards |
| Forget key | PASS — message "key removed", sessionStorage empty |
| Real browser rendering (layout, canvas sparklines, scrolling) | NOT TESTED (the canvas context was stubbed in jsdom; open the page once in a browser to inspect the sparklines visually) |
| Pause/resume of a background task that is already running | NOT TESTED (pause cancels queued work only; a running P2/P3 task finishes) |

## 5. Defects found and fixed

1. `/api/config` returned the start-up scheduler values, so after `PATCH /api/admin/params` the dashboard's parameter panel showed stale numbers (the scheduler itself was changed correctly). It now reports live values.
2. Action feedback ("cancelled", "applied…") was erased by the next 2 s refresh. It now stays for 6 s.
3. After resume the message showed `null`; it is now coerced to `false`.

Gateway tests: 47 pass.

## 6. Limits

- History is a 5 s sample series in SQLite (`history.keep_hours` = 48 in the Gateway config; the dashboard plots the last 60 min). Rows older than that are deleted by an hourly prune (added during N8; the SQL statement is exercised at Gateway start-up, a 48 h aging run was NOT TESTED).
- Dashboard parameter changes are lost on a Gateway restart (by design). Permanent changes go into `configs/gateway.yaml`.
- Prometheus metrics (`/metrics`, authenticated) are available for an external Grafana, which is not deployed.
