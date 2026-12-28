# Phase O8 — Mixed Workload Stability Test

Status: **executed (all numbers are real runs).** Frames for cameras/printer are **SIMULATED** (replayed test images through the camera/printer client identities); real devices were BLOCKED in O6/O7.
Stack: 1 unified llama-server (NP=1, MTP-2, ctx 131072, f16/f16 KV, cache-ram 8192, mmproj F16, 3-GPU layer split) + Gateway `configs/gateway_o_motion_suspect.yaml` (grace 20 s, `motion_suspect: true`), scene `patrol`.
Raw data: `results/phase_o/o_O8_*.json`, `o_O8_*_samples.json` (1480 resource/GPU samples), `o_O8R_*.json`, logs `logs/o8_*.log`, `logs/o8r_*.log`.

## 1. Main run — 10 cells × 750 s = 126 min (PASS for the ≥120-minute requirement)
Modes: Agent Priority (A) and Balanced (B) for scenarios A–E. Solo agent reference E2E = 4.47 s (cell A, agent).

| Scenario | Mode | Coding turns ok/n | E2E mean / p95 (s) | TG (tok/s) | Queue wait mean (s) | Camera analysed / submitted | Camera max gap (s) | Printer analysed / max gap | Interactive vision | Queue max |
|---|---|---|---|---|---|---|---|---|---|---|
| A single agent | agent | 88/100 | 4.47 / 8.43 | 80.9 | 0.0 | – | – | – | – | 1 |
| A | balanced | 103/103 | 4.29 / 7.73 | 81.0 | 0.0 | – | – | – | – | 1 |
| B two agents | agent | 151/157 | 6.62 / 12.5 | 80.8 | 1.81 | – | – | – | – | 2 |
| B | balanced | 135/153 | 6.86 / 12.2 | 81.7 | 1.92 | – | – | – | – | 2 |
| C agent + interactive vision | agent | 95/95 | 4.92 / 7.98 | 79.8 | 0.49 | – | – | – | 116/116 @ 4.48 s | 2 |
| C | balanced | 89/95 | 4.92 / 7.51 | 80.8 | 0.54 | – | – | – | 118/118 @ 4.36 s | 2 |
| D agent + 2 cameras | agent | 96/96 | 4.86 / 9.59 | 80.3 | 0.43 | 24 / 302 (7.9 %) | 125–128 | – | – | 3 |
| D | balanced | 87/93 | 5.09 / 9.19 | 80.2 | 0.59 | 32 / 302 (10.6 %) | 67.7 | – | – | 3 |
| E 2 agents + 2 cams + printer + video | agent | 143/143 | 7.55 / 14.1 | 80.9 | 2.84 | cameras 7.9 % (printer incl.: 28 / 353) | 126–136 | 7.8 % / 339 | – | 6 |
| E | balanced | 121/134 | 8.12 / 14.1 | 80.4 | 3.60 | cameras 11.3 % (all sources: 49 / 353) | 85–93 | 29.4 % / 100 | – | 6 |

(E cameras+printer rows come from the per-source frame tables; E also ran 2/2 background video jobs in both modes. Single run per cell, noise ≈ ±3–5 %.)
Coding turns "ok" are turns whose answer starts with the expected `CODE <secret>`; see §3 for the failures.

### Coding Agent impact (mean E2E vs the relevant baseline)
| Comparison | Agent mode | Balanced mode |
|---|---|---|
| C vs A (interactive vision) | +10.1 % | +14.7 % (vs balanced A) |
| D vs A (2 cameras) | +8.7 % | +18.6 % (vs balanced A); +13.9 % vs agent A |
| E vs B (two agents, + cams/printer/video) | +14.0 % | +18.4 % (vs balanced B); +22.7 % vs agent B |
| TG (generation speed) | 79.8–80.9 tok/s | 80.2–81.7 tok/s |

Generation speed never dropped (≥ 78 tok/s target: PASS in all 10 cells). The E2E increase comes from queueing behind one vision job (≈ 4–10 s each), not from slower decoding.

## 2. Resource stability over the 126 min (1480 samples)
| Metric | Start → end / max | Verdict |
|---|---|---|
| VRAM GPU0 / GPU1 / GPU2 | 10195→10295, 8669→8677, 10285→10291 MiB | PASS — +100 MiB at first vision use, then flat; no growth |
| GPU temperature max | 66 °C | PASS |
| GPU power max | 143 W (GPU0) | PASS |
| Backend RSS | ≈5 GB → ≈15 GB after first cell → 17.8 GB at the end (≈ +1.2 GB/h late, not plateaued) | **NOT PROVEN STABLE** — see note |
| Gateway RSS | 95 → 116 MB | PASS (bounded, small) |
| MemAvailable | 57.5 → 50.0 GB (min 49.1 GB) | PASS (no pressure) |
| Swap | 0 | PASS |

Backend RSS note: one post-run snapshot showed RssAnon 9.4 GB (bounded by `--cache-ram 8192`) and RssFile 7.1 GB (reclaimable mmap pages of the GGUF). The most likely explanation is page-cache accounting plus the prompt cache filling to its cap, but only a single snapshot exists, no time series of RssAnon, and the curve had not plateaued within 2 h. "No RAM growth" is therefore **not demonstrated**; it is reported as an open item (recommended: sample RssAnon every minute during the first production day). O5 (cache-ram sweep) showed RSS caps at 13.5 GB (8192) / 14.0 GB (16384) in a controlled run.
Also: no OOM, no CUDA error in `logs/unified.log`, backend unhealthy samples 0.

## 3. Correctness failures — harness contamination, attributed
Across the 10 cells: 1169 coding turns, 1108 correct, **61 failed (5.2 %)** = 10 whole 6-turn sessions + 1 partial turn (cells A-agent, B-agent, B-balanced, C-balanced, D-balanced, E-balanced). These are reported as measured, not removed.
Cause analysis: the harness filler text is `reports/**/*.md`; my O1/O4 reports quote earlier wrong answers (`CODE 482917`, `CODE 243902`, "I cannot provide the secret code…"), which the model then copied.
* `tools/o8_contam_check.py` (backend-direct, 12 windows per condition, `results/phase_o/o8_contam_check.json`): CLEAN corpus 12/12 correct; corpus with quoted failures 10/12; quoted failures redacted 12/12.
* The harness was fixed (`tools/n6_concurrency.py::corpus()` now excludes the Phase O report directory).
* **Re-run with the fixed harness (O8R, 5 cells × 300 s, `results/phase_o/o_O8R_*.json`)**:

| Cell | Coding ok/n | E2E mean / p95 (s) | TG | Camera analysed rate (cand.) | Max gap (s) | Leaks |
|---|---|---|---|---|---|---|
| A agent | 40/40 | 4.56 / 8.71 | 81.4 | – | – | 0 |
| B balanced | 62/62 | 7.00 / 13.5 | 80.8 | – | – | 0 |
| D balanced | 37/37 | 5.30 / 8.98 | 81.8 | 10.0 % (35 %) | 65.1 | 0 |
| E agent | 58/58 | 7.54 / 15.6 | 81.2 | cams 4.9 % (9 %), printer 9.5 % | cams 99, printer 177 | 0 |
| E balanced | 51/51 | 9.20 / 14.5 | 80.5 | cams 10 % (50–55 %), printer 35 % | cams 67, printer 83 | 0 |

248/248 coding turns correct with the fixed corpus, which supports the contamination attribution (it does not prove that no other fault exists). These short cells are not a replacement for the 126-min run (E agent: only 1 background video finished within the window and it waited 325 s in queue; balanced: 2/2).

## 4. Failure and recovery scenarios (test stack only; production 8090 not touched)
Source: `results/phase_o/o8_failure.json`, `o8_failure_F3_rerun.json`, `logs/o8_failure.log`.
| Scenario | Result | Notes |
|---|---|---|
| F1 invalid input | PASS | clean 4xx, Gateway healthy afterwards |
| F3 client disconnect / cancel | first run **FAIL**, 3 reruns PASS | All cancels confirmed backend-idle in 0.26–1.02 s. The first run failed only on the post-cancel `canary_after` check (short arithmetic canary, max_tokens 96) returning false; a standalone 20× canary gave 20/20 and the 3 reruns passed. The cause of the single failure is **undetermined**; reported as it happened |
| F5 Gateway restart | PASS | backend untouched |
| F6 llama-server graceful restart | PASS | |
| F7 llama-server `kill -9` | PASS | Gateway returned 503 while the backend was down and recovered on its own |
| Backend OOM / hardware fault | NOT TESTED (by instruction: no real OOM or hardware faults provoked) |
| Request timeout, Queue full | covered by Phase N N9 and the 66 unit tests; not re-run in O8 |

## 5. Isolation (`results/phase_o/o8_isolation.json`)
21/21 PASS: no cross-client leakage (coding A/B, camera, printer), per-class context budgets enforced, cameras cannot self-declare P0. Harness scans found 0 leaks in all cells. Single model instance verified throughout (`unique_server_processes = 1`, one llama-server PID, VRAM 29 GiB total).

## 6. Grading against the Phase O8/O10 targets
| Target | Agent mode | Balanced mode |
|---|---|---|
| ≥ 120 min continuous mixed test | PASS (126 min) | PASS |
| TG ≥ 78 tok/s | PASS (79.8–80.9) | PASS (80.2–81.7) |
| Coding E2E increase ≤ 10 % | **FAIL in E (+14 %)**; C +10.1 % marginal (above 10 %), D +8.7 % | **FAIL** (+14.7…+22.7 %) |
| Camera analysis ≥ 30 % under continuous coding | **FAIL** (7.9 %) | **FAIL** (10.6–11.3 %); printer 29.4–35 % |
| Max observation gap recorded | PASS (recorded: 125–136 s cams, 339 s printer) | PASS (67–93 s cams, 100 s printer) |
| No unbounded queue | PASS (max 6, pending/source ≤ 1) | PASS |
| No stale frame analysed | PASS | PASS |
| No indefinite vision starvation | PASS (bounded, but gap limit 120 s exceeded by 4–16 s; printer 339 s) | PASS (30 s limit **not** met: 67–93 s) |
| No OOM / CUDA errors | PASS | PASS |
| No cross-session leakage | PASS | PASS |
| Stable VRAM | PASS | PASS |
| Stable RAM | **NOT PROVEN** (backend RSS creep, see §2) | same |
| Correctness | 5.2 % turn failures in the main run attributed to harness contamination; 248/248 on the fixed re-run | same |
