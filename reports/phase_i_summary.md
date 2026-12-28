# Phase I — Summary (P0 stage: I1–I3)

Status: **I1, I2, I3 complete (DIMM re-seat done, Before/After measured). I4 complete. I5, I6 NOT TESTED (skipped by user; reports and CSVs record this, plus host-side listen/auth checks for I5).**

## I4 result in one table (details: `phase_i4_llm_regression_report.md`)

All 261 rows correctness-gated and valid; needle 3/3 at 10/50/90 % for every profile up to 128K.

| Profile | Like-for-like change after 2× host bandwidth |
|---|---|
| single_gpu (32K) | TG 32.2 → 37.0 (**+15 %**) at `-t 6`; **`-t 16` → 39.8 (+24 % vs original)**, PP 1144 → 1186 (+3 %) |
| long_context (16K–128K) | PP/TG **+0–2 %** (unchanged within noise) |
| agent (MTP-3, 128K) | PP 878 → 915 (+4 %), TG 78.3 → 82.0 (+5 %), draft acceptance 97 % (same) |
| speed (MTP-3, 16K) | TG 99 → 101 (+2 %) |

Conclusion: the 2× bandwidth mainly helps the single-GPU expert-offload fallback; dual-GPU profiles barely depend on host RAM. Only change made: `single_gpu` `-t 6` → `-t 16` (backup `configs/optimal_config.pre_phase_i.json`). MTP economics and thread/ub optimum for dual GPU unchanged.

## Key findings (BEFORE re-seating; see "AFTER" below)

| Item | Result |
|---|---|
| Board / BIOS | ASUS TUF X299 MARK 2 / BIOS 3201 (2020-09-04) |
| Memory installed | 4 × 16 GB DDR4, dual-rank, mixed kits (2 × Corsair CMD32GX4M2B3000C15, 2 × G.Skill F4-2133C15-16GVR) |
| Slots used | C1, C2, D1, D2 (2 channels × 2 DIMMs). **A1, A2, B1, B2 are empty.** |
| Running speed | **2133 MT/s** (CPU spec 2666; Corsair XMP 3000 not active) |
| Channel mode | **Dual-channel, not quad, not single.** Phase A's "single-channel DDR4-2666" inference was wrong. Direct IMC counter confirmation: NOT TESTED (needs sudo) |
| STREAM (4–6 threads) | Copy 28.7, Scale 19.4, Add 21.9, **Triad 22.1 GB/s**; saturates at 4 threads; 252 validated rows; SD ≤ 1.5 % |
| Real DRAM traffic | ≈ 29 GB/s (write-allocate corrected, derived) = ≈ 86 % of 2-channel DDR4-2133 peak (34.1 GB/s) |
| Headroom | CPU platform supports 4 × DDR4-2666 = 85.3 GB/s theoretical (≈ 2.5–3× current) |

## Recommendation (details: `phase_i3_memory_optimization_plan.md`)

1. **Move two DIMMs into the empty A1/B1 slots** so the four modules sit in A1/B1/C1/D1 (ASUS recommended 4-DIMM layout): free, reversible, expected to roughly double bandwidth (estimate ≈ 40–44 GB/s Triad, to be measured).
2. Optionally set DRAM to 2666 manually in BIOS afterwards (memtest first). Keep XMP off with the mixed kits.
3. Replacing with a matched 4 × 16 GB kit is the clean option if 2666+ is unstable. No BIOS or hardware change has been made.

## AFTER re-seating DIMMs into A1/B1/C1/D1 (user action, 2026-12-25; no BIOS change)

| Metric | Before | After |
|---|---|---|
| Slots | C1 C2 D1 D2 (2 ch × 2 DPC) | A1 B1 C1 D1 (4 ch × 1 DPC) |
| Channels with traffic (IMC counters) | NOT TESTED (DMI/bandwidth: 2) | **4, equal load (±0.1 %)** |
| Memory speed | 2133 MT/s | 2133 MT/s (unchanged) |
| STREAM Triad (8–10 t) | 22.0 GB/s | **44.0 GB/s (×2.0)** |
| STREAM Copy | 28.7 | **56.4 GB/s (×1.97)** |
| membw Triad | 22.2 | 44.1 |
| Efficiency vs theoretical (write-allocate corrected) | ≈ 86 % of 34.1 | ≈ 86 % of 68.3 |
| Threads to saturate | 4 | 8 |
| Validation | all pass | all 252 pass |

Remaining headroom is only DRAM speed (2133 → 2666 = +25 % theoretical), optional and a BIOS action for you. Service on 8090 was stopped by the reboot; it must be restarted for I4.

---

## Files

| File | Status |
|---|---|
| reports/phase_i1_memory_hardware_report.md | done |
| reports/phase_i2_memory_benchmark.md | done |
| reports/phase_i3_memory_optimization_plan.md | done |
| reports/phase_i4_llm_regression_report.md | done |
| reports/phase_i5_remote_api_validation.md | NOT TESTED (skipped) |
| reports/phase_i6_coding_agent_validation.md | NOT TESTED (skipped) |
| results/phase_i/memory_bandwidth.csv | done (label `before`) |
| results/phase_i/memory_bandwidth.csv (label `after`, +252 rows) | done |
| results/phase_i/llm_regression.csv | done (261 rows) |
| results/phase_i/remote_api.csv, coding_agent.csv | NOT TESTED placeholders |
| scripts/collect_hw_info.sh, scripts/collect_imc_channels.sh, tools/phase_i2.py, tools/stream/ | support tooling |
| logs/phase_i1_hw_raw_before/, logs/phase_i1_hw_raw_after/ | raw dmidecode / lshw / lspci / dmesg / turbostat / IMC counter output (before kept unchanged) |

## Environment notes

* **Report sync:** no Google Drive sync mechanism exists on this host; per your choice, reports stay in `~/localLLM_v2/reports`.
* **Mi Camera 360 project:** not found on this host (needed for I6). A remote OpenCode client machine is also needed for I5/I6.
* **Service:** `agent` profile on 0.0.0.0:8090 is running again (stopped during the DIMM reboot and the I4 GPU runs). No BIOS, driver, CUDA, llama.cpp or historical result was changed; `optimal_config.json` changed only for `single_gpu -t 16`.
* Historical reports are unchanged; the Phase A single-channel inference is superseded by I1 (erratum recorded in I1 §6).
* Limits: per-run CPU temperature and per-run DRAM frequency are not readable without root (turbostat snapshot 36–44 °C; DMI speed used).

## Open items

1. I5/I6 skipped by user; rerun when a remote client and the Mi Camera 360 project are available.
2. Optional: DDR4-2666 in BIOS (+25 % theoretical); only the single_gpu fallback is expected to benefit (I4).
