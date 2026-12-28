# Phase J8 — Stability and Final Deployment Validation (3 × RTX 3060)

Host AI-06 · llama.cpp 22089e2b (unchanged) · profiles in `configs/optimal_config.phase_j.json` · all test servers on **loopback :8092** with API key (`CFG=… PORT=8092 HOST=127.0.0.1 scripts/start_inference.sh <profile>`); port 8090 (production 2-GPU agent) was stopped during testing and **restored afterwards** (health OK, canary PASS, still `0.0.0.0:8090`, LAN/ZeroTier-reachable as before). The API was never exposed to the public internet.
Raw data: `results/phase_j/stability.csv` (every stress request), `restart.csv`, `power_thermal.csv` (labels `j8_*`), `logs/j8_*`. Drivers: `tools/phase_j8_stress.py`, `phase_j8_stress_run.sh`, `phase_j8_restart.sh`, `phase_j8_chain.sh`.
Safety: all runs wrapped by `tools/gpumon.py` (abort on ≥ 83 °C, new Xid/AER, or a dropped GPU). Power/cooling were confirmed by the user in J1 (850 W PSU, independent PCIe cables); no CPU burn was run alongside GPU load.

## 1. Test design
One stress cycle = (1) 120-integer generation, (2) 3-turn tool-call exchange, (3) ~60 %-of-context needle at random 10/50/90 % depth, (4) generated Python executed against unit tests (lru_ttl / expr_eval / intervals in rotation), (5) 2 follow-up questions on a 25 %-of-context document with prompt cache, and **every 4th cycle** a ≥ 90 %-full-context needle (long/short alternation). Every answer is machine-checked.

## 2. Results
| Profile | Duration | Cycles / requests | Transport errors / exceptions | needle60 | needle ≥90 % full | tool calls | digits | cache follow-ups | unit-test code | Xid/AER | Max GPU temp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **agent_3gpu** (128K, f16, MTP-2) | **33.6 min** (2016 s) | 28 / 175 | **0** | 28/28 | 7/7 | 28/28 | 28/28 | 56/56 | 22/28 † | 0 | 70 °C |
| speed_3gpu (16K, f16, MTP-3) | ≈ 6 min | 15 / 93 | 0 | 15/15 | 3/3 | 15/15 | 15/15 | 30/30 | 13/15 † | 0 | ≤ 72 °C (speed+long run) |
| long_context_3gpu (128K, f16, MTP off, ub 2048) | ≈ 10 min | 11 / 68 | 0 | 11/11 | 2/2 | 11/11 | 11/11 | 22/22 | 8/11 † | 0 | ≤ 72 °C (speed+long run) |

† All code failures are `expr_eval` unit-test failures — a model-quality flake that occurs equally with MTP OFF (J6d controlled experiment: ≈ 55 % pass at temperature 0.2). They are not server faults and are not stability failures. The stress script exits non-zero if any item fails, hence `STRESS_RC=1` in the logs. All other categories: 100 %.

Performance observed during the stress (valid rows only):
| Profile | digits TG | tool TG | code TG | needle60 PP / TTFT | needle≥90 % PP / TTFT | cache follow-up TTFT (partial hit / full hit) |
|---|---|---|---|---|---|---|
| agent_3gpu | 106.2 | 99.6 | 100.1 | 2256 / 27.6 s | 2144 / 50.1 s | 9.8 s / **0.22 s** |
| speed_3gpu | 119.7 | 105.3 | 107.4 | 2285 / 3.7 s | 2348 / 6.3 s | 2.2 s / 0.21 s |
| long_context_3gpu | 67.4 | 67.5 | 67.0 | 3863 / 16.3 s | 3815 / 28.2 s | 6.3 s / 0.19 s |

No performance drift: agent digit-TG min 105.5 over 28 cycles (mean 106.2), tool min 98.9, i.e. ±1 %.

## 3. Thermals and power (agent_3gpu stress, 2016 s)
| GPU | temp max / avg | power avg / max | SM clock avg | util avg | PCIe min | VRAM max |
|---|---|---|---|---|---|---|
| GPU0 | 67 / 60.7 °C | 90.1 / 119.2 W | 1922 MHz | 43.8 % | Gen1 (idle link state) × 16 | 9075 MiB |
| GPU1 | 70 / 63.5 °C | 88.1 / 114.0 W | 1934 MHz | 38.6 % | Gen1 × 16 | 8500 MiB |
| GPU2 | 65 / 51.3 °C | 99.4 / 117.0 W | 1897 MHz | 46.2 % | Gen1 × **8** | 10305 MiB |

* Total GPU power avg 277.6 W, peak 336.6 W (3 × 170 W limit never reached; layer split keeps one GPU busy at a time). Peak temperature 72 °C across the speed + long_context runs, ≪ 83 °C abort.
* Clock-throttle bit-mask seen: `0x1` (idle) and `0x4` (software power cap) only — no thermal (`0x40/0x20`) throttling. PCIe "Gen1" is the idle ASPM state sampled at the minimum; load-state links were verified in J1.
* No GPU Xid, no AER (firmware reports AER unsupported, so Xid is the error signal), no GPU drop, no abort.

## 4. Restart validation (`restart.csv`)
| Profile | Cycles | Result per cycle |
|---|---|---|
| agent_3gpu | 3 | start OK in 10 s (warm page cache), `/health` 200, no key → **401**, with key → 200, startup canary PASS (arithmetic, tool call, ~4K-token recall), VRAM 9069/8492/10291 MiB → released to 15/32/15 MiB after stop |
| speed_3gpu | 2 | same, VRAM 8077/7218/8869 MiB |
| long_context_3gpu | 2 | same, VRAM 9983/9502/9959 MiB |

Identical VRAM after every restart (no leak); stop script releases all GPUs. Cold start (page cache dropped) was not re-measured here (NOT TESTED).

## 5. VRAM integrity recheck (after all stress runs)
`tools/gpu_integrity_check <gpu> 30 256 0`, three GPUs concurrently (≈ 11.3–11.5 GiB of each 11.6 GiB free, 10 patterns × several chunk layouts, 2 verification reads):
GPU0 6754.1 GiB verified, **0 errors**; GPU1 6743.0 GiB, **0 errors**; GPU2 6754.1 GiB, **0 errors** → **PASS**. Peak 64 °C, ≤ 118 W per GPU.

## 6. Long-conversation / cache / overflow (from J7 session tests, 128K f16)
11-chunk growing session to 115.6K tokens: all recalls correct, TTFT with 99.9 % cached prompt 0.26–0.35 s; over-length request → HTTP 400 `exceed_context_size_error`, server stays healthy and the next request works (see J7 §6).

## 7. Profiles produced (`configs/optimal_config.phase_j.json`)
| Profile | Config | Validated |
|---|---|---|
| speed_3gpu | 16K, f16 KV, MTP-3, `-ub 512` | J8 smoke/stress (6 min); TG short 119.7 |
| **agent_3gpu** | 128K, f16 KV, **MTP-2**, `-ub 512`, `--cache-ram 8192` | J7 (needle 9/9, tool 3/3, session) + J8 34-min stress, 3 restarts |
| long_context_3gpu | 128K, f16 KV, MTP off, `-b/-ub 2048` | J7 (9/9, PP 3824) + J8 10-min stress, 2 restarts. Also the "MTP-off" fallback |
| extended_context_3gpu (EXPERIMENTAL) | 192K, q8_0 KV, MTP off, `-ub 1024` | J7 1 rep/depth (3/3); 256K option in J7; **not stress-tested** (NOT TESTED) |
| agent_2gpu | unchanged Phase I profile (q4_0, MTP-3) | Phase I; J2 baseline |
| single_gpu | unchanged Phase I profile | Phase I; J2 on 3 cards |

`configs/optimal_config.json` (production) and `configs/optimal_config.pre_phase_j.json` are untouched. `scripts/start_inference.sh` now honours an optional `CFG=<file>` override (default unchanged), so Phase J profiles start through the normal script, with API key and startup canary.

## 8. Not tested / limitations
* 192K / 256K stress, PPL beyond 8192, and MTP above 128K.
* Stress ran 33.6 min (agent) — not hours; speed/long_context were shorter smoke-stress runs.
* Cold-cache restart time; behaviour under concurrent multi-client load (`-np 1` single slot by design).
* Remote LAN/ZeroTier access to the new profiles (I5 never ran, NOT TESTED); the test server was bound to loopback only.
* No production switch has been made.
