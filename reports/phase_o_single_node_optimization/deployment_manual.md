# Deployment Manual — Phase O (Unified Qwen4 + Inference Gateway, AI-06)

Status: **prepared, not switched.** Production port 8090 has been DOWN since a host reboot that happened before Phase N; no phase started, modified or replaced it. Nothing below is applied automatically. Every step that installs units, enables autostart, changes a port, exposes the LAN or reboots needs your explicit approval.

## 1. Layout
| Item | Path |
|---|---|
| Unified server start / stop | `scripts/start_unified_server.sh`, `scripts/stop_unified_server.sh` (env-driven; refuses port 8090 and a second Qwen4 process; runs a text+vision canary) |
| Gateway start / stop | `scripts/start_gateway.sh`, `scripts/stop_gateway.sh` (`GW_HOST`, `GW_PORT`, `GATEWAY_CONFIG`) |
| Health | `scripts/gateway_health_check.sh` (0 healthy / 1 degraded / 2 down). The legacy `scripts/health_check.sh` (8090) is untouched |
| Gateway configs | agent (default): `configs/gateway_o_motion_suspect.yaml`; balanced (optional): `configs/gateway_o_balanced_ms.yaml`; Phase N best (frozen): `configs/gateway.yaml` |
| Secrets (never synced) | `configs/api_key`, `configs/gateway_clients.yaml`, `configs/gateway_client_keys.json` (mode 600) |
| systemd user units (not installed) | `deploy/systemd/phase_o/qwen4-unified.service`, `qwen4-gateway.service`, `qwen4-logrotate.{service,timer}`; logrotate `deploy/logrotate/qwen4.conf` |
| Client templates | `configs/opencode_config.gateway.json`, `configs/camera_mcp_gateway.json`, `configs/printer_mcp_gateway.json` |
| Optimal values | `optimal_agent_config.yaml`, `optimal_balanced_config.yaml` |

## 2. Recommended configuration
`NP=1`, MTP-2, ctx 131072, f16/f16 KV, `-b 2048`, `-ub 512`, `-fitt 64`, 3-GPU layer split, FA on, mmproj F16, `--cache-ram 8192` (≤ 2048 MiB makes every vision/other-client switch cost a ~56 s full re-process of a 120K session; 8192 restores in ≈1.3 s). Gateway: Agent Priority, `interactive_grace_s=20`, CPU pre-filter with `motion_suspect`. Balanced is an optional mode (more camera coverage, +14…+23 % agent E2E).

## 3. Test stack (no production impact; loopback 8091/8088)
```bash
cd /home/sihot/localLLM_v2
NP=1 MTP_N=2 CACHE_RAM=8192 LV=0 scripts/start_unified_server.sh   # ≈10 s warm page cache, 2–3 min cold
GATEWAY_CONFIG=configs/gateway_o_motion_suspect.yaml scripts/start_gateway.sh
scripts/gateway_health_check.sh
```
Stop: `scripts/stop_gateway.sh; scripts/stop_unified_server.sh`.
Switch mode without restart (not persisted): `PATCH /api/admin/params {"mode":"balanced"}` with the admin key, or the dashboard (`/dashboard`).

## 4. Install the units (NEEDS YOUR APPROVAL — reversible)
```bash
mkdir -p ~/.config/systemd/user
cp deploy/systemd/phase_o/qwen4-{unified,gateway}.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user start qwen4-gateway      # Wants= pulls in qwen4-unified first
scripts/gateway_health_check.sh
```
Validated in isolation with `-o9test` copies (13/13 PASS, see `phase_o9_deployment_report.md`). **Before starting, make sure 8090 is not running** (`ss -ltn | grep :8090`; VRAM cannot hold two Qwen4 instances; the start script refuses a second one).
Autostart (`systemctl --user enable …`) and host reboot are NOT done and NOT TESTED; they need approval. Optional log rotation: install `qwen4-logrotate.{service,timer}` and `systemctl --user enable --now qwen4-logrotate.timer`.

## 5. Switching clients (NEEDS YOUR APPROVAL)
Recommended first step: keep the Gateway on 8088 and point OpenCode at it with `configs/opencode_config.gateway.json` (insert the `opencode` client key from the key file; never paste it into reports). The legacy 8090 profile remains the rollback target. Binding the Gateway to 8090 requires editing the guard in `start_gateway.sh` and is not recommended until the legacy service is retired.
LAN / ZeroTier: bind `GW_HOST=<ZeroTier IP>` only (never `0.0.0.0` on a public interface); API keys stay mandatory. Not done.

## 6. Operations
* Health: `scripts/gateway_health_check.sh`; `GET /health`, `GET /metrics` (Prometheus), dashboard on `127.0.0.1:8088/dashboard`.
* Pause/resume background vision: dashboard or `POST /api/admin/background/pause|resume`.
* Rotate keys: `python3 tools/gen_gateway_keys.py`, distribute, restart Gateway.
* Logs: `logs/unified.log`, `logs/gateway.log` (no prompts or keys). History: SQLite configured in the Gateway YAML.
* Monitor on day 1: backend RSS (`RssAnon`) — see open item below.

## 7. Known limits (measured in Phase O)
* Under continuous coding load, camera coverage is low: Agent mode 4–8 % analysed (max gap 125–136 s), Balanced ≈ 11 % (gap 66–93 s). The ≥ 30 % target is NOT met on one NP=1 slot.
* A running coding request is never pre-empted; a queued vision job costs the agent ≈ 4–10 s.
* Per-request MTP on/off is unsupported (global).
* Backend RSS grew to 17.8 GB in 126 min (RssAnon bounded by cache-ram, RssFile reclaimable) — not proven stable.
* The CPU pre-filter does not work on an always-moving printer scene; printer frames bypass it. Qwen4 warp detection is unreliable (Phase L/N: 0/4): notify only, never sole failure criterion.
* Real Camera MCP / Printer MCP were unreachable from AI-06 (BLOCKED).
