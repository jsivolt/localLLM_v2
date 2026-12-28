# Phase O — Final Summary (AI-06 single-node, 3 × RTX 3060, Qwen4-35B-A3B UD-Q4_K_M)

All numbers are from real runs (`results/phase_o/`, `logs/`). Camera/printer streams were **SIMULATED** with replayed test images; real devices were **BLOCKED** (O6, O7). Production port 8090 was not touched (down since an earlier reboot); no systemd unit is installed or enabled; no reboot; nothing exposed to LAN.

## Phase status
| Phase | Result | Report |
|---|---|---|
| O1 grace benchmark | PASS (some repeats missing after an Orca restart — stated in the report) | phase_o1_grace_benchmark.md |
| O2 adaptive scheduler (Agent / Balanced / Vision modes, config-switchable, NP=1, no preemption) | PASS; Balanced misses its 30 s gap limit | phase_o2_adaptive_scheduler.md |
| O3 CPU vision preprocessing | PASS for cameras (SIMULATED), **FAIL** for the always-moving printer; real-camera noise NOT TESTED | phase_o3_cpu_vision_preprocessing.md |
| O4 fairness / anti-starvation | PARTIAL: bounded, no stale/unbounded queue; coverage and gap targets FAIL | phase_o4_vision_fairness.md |
| O5 KV cache | PASS (cache-ram 8192 kept; 121,731-token session, needle 24/24, no leaks) | phase_o5_kv_cache_optimization.md |
| O6 real cameras | **BLOCKED** | phase_o6_real_camera_integration.md |
| O7 Bambu P1S | **BLOCKED** | phase_o7_bambu_p1s_integration.md |
| O8 126-min mixed stability | PASS for duration/VRAM/leaks/OOM; coverage and E2E targets FAIL; RSS growth NOT PROVEN stable | phase_o8_stability_report.md |
| O9 deployment prep (isolated systemd) | PASS 13/13; enabling/reboot/LAN NOT TESTED | phase_o9_deployment_report.md |
| O10 acceptance | see below — not all criteria met | phase_o10_acceptance_report.md |

## The six questions
1. **Best AI-06 single-node configuration.** One llama-server: NP=1, MTP-2, ctx 131072, f16/f16 KV, FA on, `-b 2048 -ub 512`, `-fitt 64`, 3-GPU layer split, mmproj F16, `--cache-ram 8192`, behind the Gateway on 8088 (backend 8091) in **Agent Priority** mode with `interactive_grace_s=20` and the CPU pre-filter with `motion_suspect` (`optimal_agent_config.yaml`). Balanced is the optional alternative (`optimal_balanced_config.yaml`). Not switched into production.
2. **Text vs vision trade-off (measured).** Decode speed is never reduced (79.8–81.9 tok/s everywhere); vision costs *waiting time*, because a running request is never pre-empted. Agent mode: coding E2E within ±3 % (O2) to +6 % (O4) with cameras only, +9…+10 % with 2 cameras / interactive vision, +14 % with 2 agents + 2 cameras + printer + video. Balanced: +10…+23 %. Vision mode: +60 % (not default).
3. **Is the Coding Agent noticeably affected?** In Agent mode, mildly: TG unaffected, E2E +9–14 % under the heavier mixes (p95 up to 14–15.6 s vs 8.4 s solo). The ≤ 10 % target is met only for light mixes; it is **FAIL** for the full mixed load. The 128K context is preserved (121,731-token session verified) and no cross-session leakage was found (isolation 21/21, harness 0 leaks).
4. **Camera coverage and max observation gap (SIMULATED).** Agent mode: 4–8 % of submitted frames analysed (≈ 9–13 % of frames passing the CPU filter), max gap 124–136 s per camera (printer up to 339 s). Balanced: ≈ 10–11 % (≈ 35–55 % of filter-passed frames), max gap 65–93 s cameras, 83–100 s printer. The ≥ 30 % target is **FAIL** in both modes; the 120 s / 30 s gap limits are not met. Stale frames are never analysed and queues stay bounded (max 6). Real-camera numbers: BLOCKED.
5. **Further hardware optimization needed?** Not for the Coding Agent. For continuous multi-camera/printer coverage on top of an active agent, a single NP=1 slot is the bottleneck (not VRAM: 29 GiB used of 36 GiB, GPU temp ≤ 66 °C, ≤ 143 W). Options outside this phase's constraints: a second inference host (AI-08), or a second slot at lower per-slot context (rejected here because it would reduce context/agent speed — Phase N N6). No GPU upgrade is indicated by these results.
6. **Ready for formal production?** **Conditionally.** The package is built and passed an isolated systemd test (start order, crash recovery 28 s backend / 7 s Gateway, clean stop, single instance, log rotation). Open items: two FAIL criteria (coverage, E2E under full mix), unproven backend RSS stability (17.8 GB after 126 min, not plateaued), real Camera/Printer MCP BLOCKED, and approval-gated steps (production switch, autostart, LAN, reboot) not done. Recommend a supervised switch with Agent Priority and day-1 RSS monitoring.

## Honest caveats
* O8 main run had 61/1169 coding-turn failures (5.2 %) caused by my own reports contaminating the test filler text; verified by a backend-direct check and a fixed-harness re-run (248/248), but the pre-report O1/O2 incidents are not fully proven to have the same cause.
* One F3 (client-disconnect) canary failure with undetermined cause; 3/3 reruns and a 20× canary passed.
* Most cells are single runs (noise ±3–5 %); O1 repeats were partly lost to an Orca restart.
* Not tested: two simultaneous 120K sessions, cache-ram 4096, real OOM/hardware faults (by instruction), autostart/reboot.

## Deliverables (`reports/phase_o_single_node_optimization/`)
phase_o1…o10 reports, this summary, `optimal_agent_config.yaml`, `optimal_balanced_config.yaml`, `benchmark_results.csv` (+ `benchmark_results_o5_cache.csv`), `architecture.md`, `deployment_manual.md`, `rollback_plan.md`. Raw data: `results/phase_o/` (JSON, GPU telemetry samples, SQLite history excluded from sync), logs in `logs/`. Test code: `inference_gateway/`, `tools/o*.py`.

## Approval needed before anything else
Install/enable the units, start the unified stack while 8090 is expected, move OpenCode or bind the Gateway to 8090, bind to LAN/ZeroTier, reboot — none was done.
