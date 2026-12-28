# Architecture — Phase O Single-Node Inference Stack (AI-06)

Builds on `reports/phase_n_inference_gateway/architecture.md` (unchanged, still valid). Phase O adds adaptive scheduling and CPU frame pre-processing to the Gateway; the model server is unchanged (one Qwen4-35B-A3B instance).

```
 OpenCode (coding_agent) ─────────┐
 WebUI / scripts (interactive_vision) ┤                                   ┌─ CPU frame pre-filter (O3)  ─► suspect / skip / analyse
 Camera MCP (camera) ─────────────┼─► Gateway :8088 ─► /api/vision/frames ┤
 Printer MCP (printer) ───────────┤   FastAPI/asyncio  (auth, budgets)    └─► Scheduler (non-preemptive, NP=1)
 Batch video (batch) ─────────────┘                                            P0 agent/interactive · P1 events · P2 patrol · P3 batch
                                                                               modes: agent (default) | balanced | vision
                                                                               boundary slots · budget · overdue/suspect promotion
                                                                                   │
                                          GPU Resource Manager (NVML) ─ admission ─┘
                                                                                   ▼
                                     unified llama-server :8091 (loopback) — ONE Qwen4-35B-A3B UD-Q4_K_M + mmproj-F16
                                     NP=1 · MTP-2 · ctx 131072 · f16/f16 KV · FA · layer split on GPU0/1/2 · --cache-ram 8192
 Legacy text service :8090 — NOT RUNNING, untouched (rollback target; never run together with :8091)
```

## What Phase O changed (all in `inference_gateway/`, additive and config-switchable)

| Area | Change | Default |
|---|---|---|
| `scheduler.py` | Run modes `agent` / `balanced` / `vision` (`scheduler.mode`, runtime `PATCH /api/admin/params`, dashboard); per-mode grace, `max_gap_s`, execution budget, boundary slots (`defer_p0_queue`, `p0_wait_cap`), `overdue` and `suspect` promotion with per-source cooldown; per-source observation-gap tracking | `agent` |
| `frame_preproc.py` (new) | CPU pre-filter: 96×54 thumbnail + dHash against the last *analysed* frame, lighting compensation, ignore mask / ROI, persistent-change counter, scene change, forced 60 s keyframe, adaptive sampling hint, `max_side` downscale | off in code, on in Phase O configs |
| `app.py` / `schemas.py` / `config.py` | wiring of the pre-filter into `/api/vision/frames` (reference committed only after a successful analysis), `roi` field, mode and mode-parameter admin API, `/api/status` shows pre-filter and scheduler state | – |
| `dashboard/index.html` | mode selector and per-source observation info | – |
| `configs/` | `gateway_o_agent.yaml`, `gateway_o_balanced.yaml`, `gateway_o_motion_suspect.yaml`, `gateway_o_balanced_ms.yaml`; final: `optimal_agent_config.yaml`, `optimal_balanced_config.yaml` (in the report directory) | – |
| `deploy/` | Phase O systemd units (`deploy/systemd/phase_o/`), logrotate config and timer | not installed in production |

## Scheduling rules (unchanged invariants)
* Non-preemptive: a running request is never interrupted; slot released only after the backend confirms idle.
* Priority comes from the server-side client class; clients cannot raise it.
* Background (P2/P3) is held while a P0 request is active or within the grace period; mode parameters decide when a **request boundary** may be given to vision (budget-limited), and overdue/suspect sources are promoted at that boundary.
* Latest-frame-wins, TTL, one pending ordinary frame per source, bounded global queue; superseded/expired frames are never re-sent.
* The suspect signal is derived from CPU analysis only.

## Resource picture (measured, 3 × RTX 3060 12 GB)
Weights + KV + compute split by `-ngl auto -fitt 64`; VRAM peaks 10.3 / 8.6 / 10.3 GiB-class (MiB 10289 / 8675 / 10291) under every load; backend RSS ≈ 13.5–15.5 GB with `--cache-ram 8192`; Gateway RSS ≈ 100 MB; CPU filter ≈ 10 ms/frame.

## Multi-host
Backend registry unchanged from Phase N (AI-08 only a config entry; not touched).
