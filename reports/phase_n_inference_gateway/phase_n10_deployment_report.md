# Phase N10 — Production Deployment Preparation

**Status: prepared only. Production was NOT switched.** Port 8090 has been down since the host reboot before Phase N (never started by this phase). Nothing below has been installed or enabled. Switching requires explicit user approval.

## 1. Slot-count comparison (measured)

| | Single slot + priority queue (np=1) | Dual slot + continuous batching (np=2, `-kvu`) | Four slots (np=4, `-kvu`) |
|---|---|---|---|
| Model instances / per-session context | 1 / 131072 | 1 / 131072 (shared KV pool) | 1 / 131072 (shared KV pool) |
| VRAM peak per GPU, MiB (N6) | 10305 / 8560 / 10299 | 10321 / 8570 / 10311 | 10375 / 8620 / 10355 |
| Coding TG while another request overlaps (N6) | −0…5 % | **−21…35 %** | **−24…55 %** |
| Aggregate tok/s, burst of 20 short requests (N6) | 64 | 80 (+24 %) | 97 (+50 %) |
| Burst p95 latency (N6) | 16.4 s | 13.2 s | 11.1 s |
| Success (checked, N6) | 99.3 % | 100 % | 97.8 % (model-output slips) |
| 2 coding agents (N9 E-type load) | 728/728 ok over 60 min, TG 81.9 / 81.4, E2E 6.9 s | **10-min run: TG 45.7 / 59.6, E2E 8.3 s, 6 failed code checks in one conversation** (agent1; HTTP 200, not an infrastructure error) | not run (NOT TESTED) |
| Coding + camera @5 s (N9 C-type) | TG 81.8, camera 0/61 analysed (policy hold) | TG 82.8 (solo agent), camera **still 0/61 analysed** | not run |
| Needs extra Gateway logic | none | KV-pool admission (implemented in N6) | same |
| MTP per request | unsupported | unsupported | unsupported |

Key reading of the np=2 N9 rows (run on this phase's final code, ports 8091/8088, `results/phase_n/n9_C_np2.json`, `n9_E_np2.json`): the Gateway's background-hold policy is slot-agnostic (P2/P3 wait while any P0 is queued/active/within grace), so simply raising np does **not** give the cameras any coverage — frames were superseded exactly as at np=1. And with two coding agents running, np=2 made things *worse* for them than np=1 (TG −25 % / −27 %, E2E +20 %), because both decode concurrently on time-shared GPUs. A "let one background request use the spare slot" policy is **NOT IMPLEMENTED / NOT TESTED**; N6 predicts it would cost the coding agent 20–35 % decode speed whenever a frame is analysed.

**Decision: np=1 + priority queue** (matches N6 §4). It is the only option that keeps the Coding Agent at solo speed with 128K context and has a 60-min mixed-load proof.

## 2. Recommended configuration

Unified llama-server (see `scripts/start_unified_server.sh`, `reports/.../optimal_gateway_config.yaml`):
`-np 1`, `-c 131072`, layer split over 3 GPUs (auto), `-b 2048 -ub 512`, Flash Attention, KV f16/f16, MTP-2, `--mmproj models/mmproj/mmproj-F16.gguf`, `--fit-target 64`, `--cache-ram 8192`, `--metrics`, bound to 127.0.0.1:8091.

Gateway (`configs/gateway.yaml`): bind 127.0.0.1:8088 (change `GW_HOST` to the LAN/ZeroTier address only with the API key enabled and after approval), per-client keys in `configs/gateway_client_keys.json` (secret, never synced), class budgets and priorities as in N3/N5, `interactive_grace_s: 20`, `starvation_s: 300` (P3 released at 600 s), max queue 64 (+16 reserved for P0), cancel confirmation via `/slots`.

Tunable that matters (from N9): `interactive_grace_s`
| value | Coding Agent | Camera coverage during continuous coding |
|---|---|---|
| 20 s (default, **recommended**) | solo speed (TG −1 %) | ~0 % (1 of 1440 frames in 60 min) |
| 2 s (C2) | E2E +59 %, −27 % requests | 30/61 analysed, 30/30 correct |
| 5–10 s | NOT TESTED | NOT TESTED |

If continuous camera/printer coverage is a hard requirement, the measured options are: (a) accept grace=2 s (coding penalty above), (b) np=2 with a spare-slot policy (not implemented; coding −20…35 %), (c) run the vision workloads on AI-08 or when no agent is active. Coverage is unaffected while the backend is idle (N7: 14/14 analysed, 22 motion-gated).

## 3. Files prepared
| Item | Path | State |
|---|---|---|
| Unified server start/stop | `scripts/start_unified_server.sh`, `stop_unified_server.sh` | tested (many restarts, canary) |
| Gateway start/stop/health | `scripts/start_gateway.sh`, `stop_gateway.sh`, `gateway_health_check.sh` | tested |
| systemd user units | `deploy/systemd/qwen4-unified.service`, `qwen4-gateway.service` | pass `systemd-analyze verify --user`; **not installed, start NOT TESTED** |
| Gateway config | `configs/gateway.yaml`, `reports/.../optimal_gateway_config.yaml` | in use for all tests |
| OpenCode | `configs/opencode_config.gateway.json` (template, `<KEY>` placeholder; points to 8088, 131072 ctx, 16384 output limit via class cap) | valid JSON; existing `configs/opencode_config.json` untouched |
| Camera MCP | `configs/camera_mcp_gateway.json` | template; real RTSP NOT TESTED |
| Printer MCP | `configs/printer_mcp_gateway.json` | template; real P1S NOT TESTED; notify-only |
| Rollback | `reports/.../rollback_plan.md` | written; the steps that touch systemd NOT TESTED |
| Manual / API / architecture | `deployment_manual.md`, `api_reference.md`, `architecture.md` | written |

Existing OpenAI-compatible clients keep working: the Gateway exposes `/health`, `/v1/models`, `/v1/chat/completions` (stream + tools + images + video) with the same schemas; only base URL and key change.

## 4. Switch plan (needs user approval — nothing executed)
1. Confirm 8090 is still down and no Qwen4 process is running (`ps`, `ss -ltn`).
2. Start the unified server (`scripts/start_unified_server.sh`); wait for the built-in text+vision canary.
3. Start the Gateway on 8088 and run `scripts/gateway_health_check.sh`.
4. Point OpenCode at 8088 using the key-filled copy of `opencode_config.gateway.json` (keep the old config as fallback).
5. Optional: install the user units (`systemctl --user link …`, `enable --now`; `loginctl enable-linger` needs no root only if already permitted — NOT TESTED) so that services survive reboot.
6. If 8090 must be the public port: run the Gateway with `GW_PORT=8090` only after the user confirms (the scripts currently refuse 8090 on purpose).
Rollback: stop gateway + unified server, restore previous client configs (rollback_plan.md). Phase A–L configs were not modified.

## 5. Production-readiness gaps (honest list)
NOT TESTED: real camera/printer, systemd lifecycle, real GPU OOM, Xid injection, soak > 60 min on final code (60-min run was pre-fix; 15-min post-fix run passed), np=4 mixed scenario, grace values between 2 s and 20 s, browser rendering of the dashboard, pausing an already running background task, LAN/ZeroTier exposure.
