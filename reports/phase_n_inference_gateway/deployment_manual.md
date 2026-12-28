# Deployment Manual — Unified Qwen4 Server + Inference Gateway (AI-06)

Status: **prepared, not switched.** Production port 8090 was down at the start of Phase N (after a reboot) and was never started or modified by this phase. Nothing below is applied automatically; every step that stops a service or changes a port needs your confirmation.

## 1. Layout
| Item | Path |
|---|---|
| Unified server start / stop | `scripts/start_unified_server.sh`, `scripts/stop_unified_server.sh` (env-driven, refuses port 8090, refuses a second Qwen4 process, runs a text+vision canary) |
| Gateway start / stop | `scripts/start_gateway.sh`, `scripts/stop_gateway.sh` |
| Health | `scripts/gateway_health_check.sh` (exit 0 healthy / 1 degraded / 2 down). The legacy `scripts/health_check.sh` for 8090 is untouched |
| Config | `configs/gateway.yaml` (+ `configs/gateway_clients.yaml`, `configs/gateway_client_keys.json` — secret, mode 600, never synced) |
| Optimal values | `reports/phase_n_inference_gateway/optimal_gateway_config.yaml` |
| systemd user units (not installed) | `deploy/systemd/qwen4-unified.service`, `deploy/systemd/qwen4-gateway.service` |
| Client configs (templates) | `configs/opencode_config.gateway.json`, `configs/camera_mcp_gateway.json`, `configs/printer_mcp_gateway.json` |

## 2. Recommended configuration (details and evidence in N6/N9/N10 reports)
`NP=1`, MTP-2, ctx 131072, f16 KV, `-ub 512`, `-b 2048`, `-fitt 64`, 3-GPU layer split, `--cache-ram 8192`, mmproj F16 — exactly the Phase J/L best profile. Gateway: priority queue with `interactive_grace_s=20`.

## 3. First start (test stack on 8091 / 8088, no production impact)
```bash
cd /home/sihot/localLLM_v2
NP=1 MTP_N=2 scripts/start_unified_server.sh     # ~2–3 min (model load + canary)
scripts/start_gateway.sh                          # loopback :8088
scripts/gateway_health_check.sh
```
Stop: `scripts/stop_gateway.sh; scripts/stop_unified_server.sh`.

## 4. Switching production (REQUIRES YOUR APPROVAL — not executed)
Goal: OpenCode talks to the Gateway; the single model instance serves text and vision.
1. Confirm 8090 is not running (`ss -ltn | grep :8090`; if the legacy service was started again, run `scripts/stop_inference.sh` first — two Qwen4 instances do not fit and would be refused by the start script).
2. Start the unified server and gateway (section 3).
3. Option A (no client change): bind the gateway to `GW_PORT=8090` — `GW_PORT=8090` is refused by `start_gateway.sh` on purpose; edit the guard only after approval. Option B (recommended first step): keep 8088, point OpenCode at `http://<ai06>:8088/v1` using `configs/opencode_config.gateway.json`; the old 8090 profile stays as the rollback target.
4. Network exposure: the gateway binds `127.0.0.1`. To allow LAN/ZeroTier set `GW_HOST=<ZeroTier IP>` (never `0.0.0.0` on a public interface) and keep API keys mandatory. Not done in this phase.
5. Optional boot persistence (user units; `loginctl enable-linger sihot` is needed for start without login and requires root — NOT TESTED):
```bash
mkdir -p ~/.config/systemd/user && cp deploy/systemd/qwen4-*.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now qwen4-unified qwen4-gateway
```
The unit files pass `systemd-analyze verify`; starting them through systemd is **NOT TESTED**.

## 5. Operations
* Health: `scripts/gateway_health_check.sh`; Gateway `GET /health`, `GET /metrics` (Prometheus), dashboard `http://127.0.0.1:8088/dashboard` (enter the admin key in the page).
* Pause background vision: dashboard button or `POST /api/admin/background/pause`.
* Change slot count: `NP=2 KVU=1 scripts/start_unified_server.sh`, then restart the gateway (it reads `total_slots` at start). Not recommended for the Coding Agent (N6).
* Rotate keys: `python3 tools/gen_gateway_keys.py` (regenerates `gateway_clients.yaml` / `gateway_client_keys.json`; distribute the new keys, restart the gateway).
* Logs: `logs/unified.log`, `logs/gateway.log` (no prompts or keys). History: `results/phase_n/gateway_history.sqlite` (pruned hourly to `keep_hours`).

## 6. Dependencies installed by Phase N (user site, no root)
fastapi 0.162.5, uvicorn[standard] 0.54.0, httpx 0.29.0, pydantic 2.14.4, nvidia-ml-py, prometheus-client, pytest 9.2.0, pytest-asyncio 1.5.0. Rollback: `pip uninstall` those packages (see `rollback_plan.md`).

## 7. Known operational limits
* Camera patrol frames are not analysed while a coding agent keeps the backend busy (by design, N7/N9). Use the grace parameter, a dedicated slot, or AI-08 if continuous camera coverage is required.
* Per-request MTP on/off is not supported by this llama.cpp build.
* Qwen4 warp detection is unreliable (Phase L); printer output is advisory only.
