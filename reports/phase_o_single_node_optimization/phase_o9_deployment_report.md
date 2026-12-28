# Phase O9 — Production Deployment Preparation

Status: **units prepared and validated in an isolated user-level systemd test; nothing installed permanently, nothing enabled, no reboot, 8090 untouched, no LAN exposure.** Production switch, autostart, reboot and LAN binding all need your approval (see §5).

## 1. Deliverables
| Item | Path |
|---|---|
| Unified model server unit | `deploy/systemd/phase_o/qwen4-unified.service` |
| Gateway unit | `deploy/systemd/phase_o/qwen4-gateway.service` |
| Log rotation | `deploy/logrotate/qwen4.conf`, `deploy/systemd/phase_o/qwen4-logrotate.{service,timer}` |
| Start / stop | `scripts/start_unified_server.sh`, `stop_unified_server.sh`, `start_gateway.sh`, `stop_gateway.sh` |
| Health check | `scripts/gateway_health_check.sh` (0 healthy / 1 degraded / 2 down) |
| Isolated test | `tools/o9_systemd_test.py`, raw result `results/phase_o/o9_systemd.json`, log `logs/o9_systemd.log` |
| Configs | `optimal_agent_config.yaml`, `optimal_balanced_config.yaml`, `configs/opencode_config.gateway.json`, `configs/camera_mcp_gateway.json`, `configs/printer_mcp_gateway.json` |
| Manuals | `deployment_manual.md`, `rollback_plan.md` |

Design points
* Ordering: Gateway `After=` + `Wants=` the unified unit (not `Requires=`/`BindsTo=`), so a backend restart does not take the Gateway down; the Gateway reports 503 while the backend is away and recovers by itself.
* Automatic restart: `Restart=on-failure` (backend `RestartSec=20`, start-limit 3 per 900 s; Gateway `RestartSec=5`, 5 per 300 s).
* Graceful shutdown: `ExecStop` scripts, `KillMode=control-group`, `TimeoutStopSec` 90 / 40 s.
* Duplicate-load protection: the start script refuses a second Qwen4 process (pgrep guard) and refuses port 8090.
* Gateway `SuccessExitStatus=4`: start script exits 4 when the backend is still loading; not a failure.
* Client API keys: per-client keys in `configs/gateway_clients.yaml` (hashes) and `configs/gateway_client_keys.json` (mode 600, never synced); keys are never written to logs or reports.
* Log rotation: size 50M, 7 rotations, compress, `copytruncate`.

## 2. Isolated validation (run 2026-12-28, user systemd, `-o9test` unit names, all removed afterwards)
13/13 checks PASS (`o9_systemd.json`, total 81 s because the model loads from a warm page cache):
| Check | Result | Measurement |
|---|---|---|
| `systemd-analyze --user verify` both units | PASS | no warnings |
| Start Gateway pulls backend first | PASS | backend ready 10.3 s; backend entered active before Gateway |
| Single model instance | PASS | 1 llama-server PID; VRAM 10189 / 8663 / 10271 MiB |
| Health check script | PASS | rc 0 |
| Duplicate model load refused | PASS | second start exited rc 1, still 1 llama-server |
| Chat request through the Gateway | PASS | |
| Backend `kill -9` | PASS | systemd restarted it in 28.1 s (20 s RestartSec + load); Gateway PID unchanged, `NRestarts`=0 for Gateway; Gateway healthy again 2.1 s after backend; VRAM identical to before (no leak) |
| Gateway `kill -9` | PASS | restarted in 7.1 s, backend untouched |
| Gateway restart | PASS | 1.6 s |
| Backend restart | PASS | 8.3 s, single instance, Gateway healthy after 0.1 s |
| Stop both units | PASS | Gateway 0.5 s, backend 1.1 s; VRAM 15 / 215 / 15 MiB; ports closed; 0 llama-server |
| Units not enabled | PASS | `is-enabled` = disabled |
| Cold start after stop | PASS | one model instance |
| Log rotation (temp copy, 4 MB file, size 1M) | PASS | `copytruncate` rotated and truncated; real config dry-run parses (logs below threshold); logrotate timer/service verify clean |

Caveats / honesty notes
* The first run of the test reported `gateway_pid_unchanged = False`. Cause: the test checked Gateway `/health == 200` right after the backend recovered, while the Gateway still returned 503; the journal showed no Gateway restart. The check was corrected to use PID/`NRestarts` and re-run (run 1 kept as `o9_systemd_run1.json`). Also, a first invocation aborted because the harness `pgrep` matched its own shell; fixed (`[l]lama-server`).
* A short `timeout 20` probe killed the test mid-way once; the leftover test units were stopped and removed by hand before the final run.
* The test used the real scripts/ports 8091/8088 (loopback), not a copy; production 8090 was never started.
* NOT TESTED: boot-time start / `enable` (needs approval), host reboot, `loginctl` linger behaviour across a reboot (`Linger=yes` is reported by the system but was not exercised), system-level (root) units, LAN/ZeroTier binding, and the hourly logrotate timer actually firing.
* Real-device (camera / printer MCP) use of the keys: BLOCKED (O6/O7).

## 3. Resulting configuration
Unchanged from the Phase J/L/N best server profile plus the Phase O Gateway changes (modes, CPU pre-filter with `motion_suspect`, `grace 20`). See `optimal_agent_config.yaml` (default) and `optimal_balanced_config.yaml` (optional).

## 4. Client configuration
* OpenCode: `configs/opencode_config.gateway.json` — baseURL `http://127.0.0.1:8088/v1`, key = `opencode` client key, context 131072, output 16384, compaction reserved 19661 (15 %), header `X-Session-Id`. Rollback target `configs/opencode_config.json` (port 8090).
* Camera MCP: `configs/camera_mcp_gateway.json` (client `camera_front` / `camera_garage`, stateless, 1280×720, 5 s, TTL 10 s). Printer MCP: `configs/printer_mcp_gateway.json` (client `printer_p1s`, 15 s, notify-only). Both are templates; actual device connection BLOCKED.

## 5. Approvals required (none given yet)
1. Install units into `~/.config/systemd/user` and `daemon-reload` (reversible).
2. `systemctl --user enable` (autostart at login/boot).
3. Starting the unified stack while the legacy 8090 service is expected to be used (VRAM does not fit both).
4. Moving OpenCode to :8088 or binding the Gateway to 8090.
5. LAN / ZeroTier binding of the Gateway.
6. Any host reboot.

## 6. Verdict
Deployment package: **PASS (isolated systemd test)**. Production-readiness is addressed in `phase_o10_acceptance_report.md`.
