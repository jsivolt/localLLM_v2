# Phase I2 — Memory Bandwidth Benchmark

Label `before` (current DIMM layout: C1/C2/D1/D2, 2133 MT/s). Data: `results/phase_i/memory_bandwidth.csv` (252 rows). Harness: `tools/phase_i2.py`. Re-run with label `after` after any DIMM change.

## 1. Method

| Item | Value |
|---|---|
| Tools | Reference **STREAM** v5.10 (`tools/stream/stream_omp`, `-O3 -march=native -fopenmp`, 20 iterations) and the existing `tools/membw` (cross-check) |
| Array size | STREAM: 3 × 160 M doubles = **3 × 1.28 GB (3.8 GB)**; L3 = 16.5 MiB → ≈ 230× larger than cache, so no cache inflation |
| Threads | 1, 2, 4, 6, 8, 10, 20 |
| Repeats | 3 per cell (best-of-20 inside each STREAM run, as in the STREAM standard) |
| Binding | STREAM: `spread` and `unbound`; membw: `spread` |
| Validation | STREAM's built-in result check passed on every run (`ok=True`, 63/63) |
| CPU frequency | mean of the busiest *n* CPUs during each run (`/proc/cpuinfo`); CPU utilisation from `/proc/stat` |
| Memory frequency | 2133 MT/s (DMI configured speed; DDR4 has no runtime OS readout) |
| CPU temperature | per-run: **NOT AVAILABLE** (no root / no coretemp hwmon). Single `turbostat` snapshot during the benchmark window: core/package 36–44 °C |
| Concurrent load | llama-server (agent profile) was running but idle |

## 2. STREAM results (GB/s, mean ± SD of 3 runs, `spread`)

| Threads | Copy | Scale | Add | Triad | CPU MHz | CPU util % |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20.55 ± 0.05 | 13.63 ± 0.29 | 14.13 ± 0.13 | 14.37 ± 0.04 | 3855 | 5 |
| 2 | 27.41 ± 0.13 | 18.07 ± 0.07 | 19.54 ± 0.07 | 19.96 ± 0.02 | 3819 | 10 |
| 4 | **28.66 ± 0.07** | 19.39 ± 0.01 | 21.87 ± 0.01 | **22.11 ± 0.05** | 3736 | 20 |
| 6 | 28.25 ± 0.08 | 19.30 ± 0.02 | 21.99 ± 0.01 | 22.04 ± 0.01 | 3741 | 29 |
| 8 | 27.62 ± 0.09 | 19.30 ± 0.01 | 21.83 ± 0.03 | 21.95 ± 0.00 | 3734 | 38 |
| 10 | 27.44 ± 0.03 | 19.13 ± 0.02 | 21.59 ± 0.01 | 21.70 ± 0.01 | 3738 | 48 |
| 20 | 26.19 ± 0.02 | 18.57 ± 0.00 | 20.26 ± 0.00 | 20.24 ± 0.04 | 3735 | 95 |

`unbound` is within ±0.2 GB/s of `spread` for every cell (e.g. Triad 4 t: 22.11 vs 22.11; 20 t: 20.19 vs 20.24), so thread placement is not a factor.

## 3. membw cross-check (GB/s, `spread`)

| Threads | Copy | Triad |
|---:|---:|---:|
| 1 | 14.20 | 14.73 |
| 2 | 18.30 | 20.30 |
| 4 | 19.70 | 22.20 |
| 6 | 19.80 | 22.20 |
| 8 | 19.60 | 22.10 |
| 10 | 19.43 | 21.90 |
| 20 | 18.80 | 21.27 |

membw Triad (22.2 GB/s at 4–6 t) agrees with STREAM Triad (22.1) within 0.5 %. All results validated. Variance is tiny (SD ≤ 0.3 GB/s, ≤ 1.5 %); the CPU stayed at 3.5–3.9 GHz, so results are not frequency-limited.

## 4. Observations

* **Saturation at 4 threads.** One thread reaches 14.4 GB/s Triad, two 20.0, four 22.1; more threads add nothing, and 20 threads (SMT) lose ≈ 8 %. This is a DRAM-limited, not core-limited, curve. It matches Phase E's finding that thread count above ~4–6 is irrelevant.
* **Reported bandwidth under-counts real DRAM traffic.** STREAM counts only the bytes the program reads and writes; on a write-allocate cache a store also reads the line first. Corrected bus traffic (derived estimate):

| Kernel | Reported | Bus factor | Estimated DRAM traffic |
|---|---:|---:|---:|
| Scale (1 read + 1 write) | 19.4 | ×1.5 | ≈ 29.1 |
| Add (2 read + 1 write) | 21.9 | ×4/3 | ≈ 29.2 |
| Triad (2 read + 1 write) | 22.1 | ×4/3 | ≈ 29.5 |
| Copy (library memcpy, streaming stores, no write-allocate) | 28.7 | ×1.0 | ≈ 28.7 |

Four independent kernels converge on **≈ 29 GB/s of real DRAM traffic**. (The factors assume write-allocate for Scale/Add/Triad and non-temporal stores for Copy; this is inferred from the results, not measured with counters.)

## 5. Gap to theoretical bandwidth

Theoretical peak = channels × 8 B × MT/s.

| Assumption | Theoretical | Measured Triad (22.1) | Corrected DRAM traffic (≈29.3) |
|---|---:|---:|---:|
| 1 channel DDR4-2133 | 17.1 | **exceeded (129 %)** → impossible | exceeded |
| **2 channels DDR4-2133 (layout in I1)** | **34.1** | 65 % | **≈ 86 %** |
| 4 channels DDR4-2133 | 68.3 | 32 % | 43 % |
| 4 channels DDR4-2666 (CPU spec) | 85.3 | 26 % | 34 % |

Interpretation:

1. The data rule out **single-channel** operation (a single DDR4-2133 channel cannot exceed 17.1 GB/s).
2. The data fit **2 channels at 2133 MT/s with ~86 % efficiency**, which is typical of a healthy dual-channel DDR4 system. A genuinely quad-channel DDR4-2133 system would normally score ≥ 50 GB/s Triad, and this one saturates at 22 GB/s regardless of threads.
3. Therefore the measurement is consistent with, but does not by itself prove, the DMI layout (channels C+D only). Direct confirmation by IMC channel counters is available via `sudo scripts/collect_imc_channels.sh` (**NOT TESTED**: needs root).
4. Shortfall versus the CPU's quad-channel DDR4-2666 capability: 85.3 → ≈ 29 GB/s real traffic, i.e. **≈ 2.9× of headroom**, from channel count (2×) and speed (1.25×).

## 6. Limits

* No per-run CPU temperature or per-run memory-frequency readout (no root); DMI configured speed used.
* No hardware-counter cross-check of channel traffic (**NOT TESTED**, needs sudo).
* Test ran while llama-server was resident (idle); GPU load was zero.

---

## 7. AFTER re-seating (label `after`, DIMMs in A1/B1/C1/D1, still 2133 MT/s)

Same harness, array size, threads, repeats; llama-server was **not running** (host rebooted for the DIMM change). 252 new rows, all STREAM validations passed, 0 failures. Rows are in the same CSV with `label=after`; `before` rows are untouched.

### STREAM `spread` (GB/s, mean ± SD of 3) and change vs before

| Threads | Copy | Scale | Add | Triad | Triad before | **Triad ×** | CPU MHz | CPU util % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 21.76 ± 0.01 | 14.28 ± 0.05 | 14.31 ± 0.03 | 14.49 ± 0.12 | 14.37 | 1.01 | 3855 | 5 |
| 2 | 40.57 ± 0.34 | 26.96 ± 0.39 | 26.33 ± 0.08 | 26.79 ± 0.11 | 19.96 | 1.34 | 3807 | 10 |
| 4 | 54.00 ± 0.23 | 34.59 ± 0.25 | 38.61 ± 0.14 | 38.68 ± 0.05 | 22.11 | 1.75 | 3696 | 19 |
| 6 | 56.42 ± 0.04 | 37.67 ± 0.06 | 42.35 ± 0.13 | 42.28 ± 0.14 | 22.04 | 1.92 | 3665 | 28 |
| 8 | 56.23 ± 0.10 | 38.91 ± 0.10 | 43.92 ± 0.06 | 43.87 ± 0.07 | 21.95 | 2.00 | 3668 | 35 |
| **10** | 55.85 ± 0.13 | 38.70 ± 0.10 | 43.72 ± 0.04 | **43.97 ± 0.04** | 21.70 | 2.03 | 3633 | 44 |
| 20 | 54.00 ± 0.07 | 39.19 ± 0.12 | 43.97 ± 0.05 | 43.94 ± 0.04 | 20.24 | 2.17 | 3605 | 92 |

`unbound` STREAM agrees within ±0.4 GB/s (Triad 10 t: 44.00; 20 t: 43.93). membw cross-check (spread) Triad: 1 t 15.43, 2 t 28.30, 4 t 39.53, 6 t 42.73, 8 t 44.00, 10 t 44.17, 20 t 44.03 GB/s — agrees with STREAM Triad within 0.5 % at ≥ 8 threads; membw/STREAM both give **44 GB/s**. SD ≤ 0.4 GB/s (≤ 1 %).

### Before / After (best, 8–10 threads)

| Metric | Before | After | Change |
|---|---:|---:|---:|
| Triad | 22.0 | **44.0 GB/s** | **×2.0 (+100 %)** |
| Copy | 28.7 (4 t) | **56.4 GB/s** | ×1.97 |
| Threads to saturate | 4 | 8 | single thread unchanged (14.4–14.5), it is core-limited |
| Active channels | 2 (DMI + inferred) | **4 (IMC counters)** | |
| Memory speed | 2133 | 2133 | unchanged |

### Gap to theoretical (4 channels)

| Reference | Theoretical | Measured Triad 44.0 | Corrected DRAM traffic (×4/3 ≈ 58.7) |
|---|---:|---:|---:|
| 4 × DDR4-2133 (current) | 68.3 | 64 % | **≈ 86 %** |
| 4 × DDR4-2666 (CPU spec) | 85.3 | 52 % | 69 % |

Efficiency is the same ≈ 86 % as before, i.e. the doubling comes entirely from channel count and the layout is behaving normally. The remaining headroom is memory speed: 2133 → 2666 would raise the theoretical peak by 25 % (68.3 → 85.3 GB/s, i.e. a further ≈ 1.25× if efficiency holds; estimate, not measured).

Observations: scaling is now linear to ~8 threads (so CPU threads matter again until 8, whereas before the curve flattened at 4); 20-thread SMT is neutral (≈ −0 %) after versus −8 % before. CPU stayed 3.6–3.9 GHz. Per-run CPU temperature still NOT AVAILABLE (idle turbostat 23–24 °C).
