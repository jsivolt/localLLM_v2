# Phase O10 — Final Acceptance

Every row is graded from real measurements in O1–O9. PASS / FAIL / BLOCKED / NOT TESTED; unmet targets are **not** marked PASS. Camera / printer frames in all load tests were **SIMULATED** (real devices BLOCKED).

## Coding Agent
| Criterion | Target | Measured | Verdict |
|---|---|---|---|
| Generation speed | ≥ 78 tok/s | 79.8–81.9 tok/s in every O1/O2/O4/O8 cell (agent and balanced) | **PASS** |
| E2E latency increase | ≤ 10 % | Agent mode: ±3 % in the O1/O2 cells and +5…+6 % in O4 (cameras only), C +10.1 %, D +8.7 %, E +14.0 % vs two-agent baseline. Balanced: +10…+23 % | **FAIL** (Agent: only passes with cameras alone or ≈ borderline with interactive vision; fails with the full mixed load. Balanced: FAIL) |
| Context | 131072 | Server runs `-c 131072`, NP=1; 121,731-token session built, restored and needle-checked 24/24 (O5) | **PASS** |
| No cross-session leakage | 0 | 0 harness leaks in all cells; isolation suite 21/21; O5 leak probes 8/8 clean | **PASS** |
| Answer correctness (test harness) | – | Main run 1108/1169 turns; the 61 failures were attributed to corpus contamination by my own reports (backend-direct check 12/12 clean vs 10/12 with quotes) and 248/248 on a fixed-harness re-run. Attribution supported by small samples, not proven for every earlier O1/O2 incident | **PASS with caveat** |

## Vision
| Criterion | Target | Measured (simulated frames) | Verdict |
|---|---|---|---|
| Camera analysis rate under sustained mixed load | ≥ 30 % | Agent mode 4.1–7.9 % (7.4 % with `motion_suspect`); Balanced 9.8–11.3 % (13.9 % all sources); printer 7.8 % (agent) / 29–35 % (balanced) | **FAIL** (both modes) |
| Max observation gap recorded | recorded | Agent cams 124–136 s, printer 177–339 s; Balanced cams 65–93 s, printer 83–100 s; Vision mode 17–20 s (+60 % agent E2E, not default) | **PASS** (recorded); the configured limits (120 s agent / 30 s balanced) are **not met** (agent +4…+16 s over, balanced 2–3× over) |
| No indefinite starvation | – | Every source analysed repeatedly within bounded gaps in all 10 O8 cells; anomaly events detected 3/3 with `motion_suspect` | **PASS** |
| No unbounded queue | – | queue max 6, pending ≤ 1 per source | **PASS** |
| No stale frame accumulation / analysis | – | 0 stale frames analysed; expired frames dropped and counted | **PASS** |
| CPU pre-filter | – | −91 % GPU requests on a static scene; always-moving printer scene defeats it (94 % false analyses without ROI, 15.8 % with hand ROI) → printer bypasses it | **PASS** for cameras / **FAIL** for printer (documented limit) |
| Real camera (O6) / real P1S (O7) | – | route/credentials unavailable from AI-06 | **BLOCKED** |
| Warp / spaghetti reliability | – | Phase N warp detection 0/4; Notify-only; not sole criterion | **LIMITATION** |

## System
| Criterion | Measured | Verdict |
|---|---|---|
| Single Qwen4 instance | 1 llama-server PID in every phase; duplicate start refused (O9) | **PASS** |
| Three RTX 3060 only, no AI-08 | yes | **PASS** |
| No unexpected OOM / CUDA errors | none in 126-min run, O5, O9 | **PASS** |
| Stable VRAM | 10195→10295 / 8669→8677 / 10285→10291 MiB over 126 min | **PASS** |
| Stable RAM | MemAvailable min 49.1 GB, swap 0, Gateway RSS 95→116 MB; **backend RSS grew to 17.8 GB, not plateaued** | **NOT PROVEN** |
| 120-minute mixed workload | 126 min, both modes, plus failure scenarios | **PASS** |
| Failure recovery | F1/F5/F6/F7 PASS, F3 first run FAIL (undetermined cause) then 3/3 reruns PASS; O9 systemd crash recovery PASS | **PASS with caveat** |
| KV / prefix cache | cache-ram 8192: 1.3 s return after vision/other-client request (vs 56 s with ≤ 2048); no swap | **PASS** |
| Systemd deployment (isolated) | 13/13 PASS | **PASS** |
| Autostart, reboot, LAN, production switch | not requested/approved | **NOT TESTED** |

## Trade-off decision (per the Phase O rule)
Coverage ≥ 30 % and Coding Agent E2E ≤ +10 % **cannot both be met** on one NP=1 slot: vision work is non-preemptive, so any analysed frame occupies the slot for ≈ 4–10 s. Therefore: (1) the Coding Agent is protected; (2) **Agent Priority remains the default** (`optimal_agent_config.yaml`); (3) **Balanced is provided as an optional profile** (`optimal_balanced_config.yaml`); (4) actual trade-off: Agent ≈ 4–8 % coverage at ≤ +10…+14 % E2E; Balanced ≈ 11 % coverage at +14…+23 %; Vision mode up to 39 % coverage at +60 %; (5) the two failed acceptance rows above stay FAIL.

## Production readiness
**Conditionally ready for a supervised switch, not unconditionally accepted.** The software package is deployable and validated in isolation (O9), but: two acceptance criteria FAIL (camera coverage; E2E under the full mixed load), backend RSS stability is unproven, real camera/printer integration is BLOCKED, and the 8090 production switch, autostart, LAN exposure and reboot have not been approved or tested. Suitable use today: Coding Agent + interactive vision + low-rate best-effort monitoring, with the RSS check on day 1.
