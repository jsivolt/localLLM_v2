# Phase J1 — Triple-GPU Hardware Validation

Host AI-06 · ASUS TUF X299 MARK 2 · i9-9820X · 3 × GeForce RTX 3060 · driver 595.112.07 (unchanged) · CUDA 13.0 toolkit (unchanged)
Date: 2026-12-26. Raw logs: `logs/phase_j/`, data: `results/phase_j/power_thermal.csv`.

**Verdict: PASS.** All three GPUs are detected, VRAM integrity 0 errors (solo and concurrent), CUDA compute PASS, PCIe transfer PASS, no Xid / AER / fall-off-bus messages. Triple-GPU deployment is not blocked.

## 1. Device inventory

| CUDA/nvidia-smi ID | UUID | PCI Bus ID | Vendor (subsystem) | VBIOS | Total VRAM | Free at idle | Power limit |
|---|---|---|---|---|---|---|---|
| 0 | GPU-b74d683a-09bd-1e5a-cf15-65e27a12708e | 0000:17:00.0 | eVGA | 94.06.14.40.45 | 12288 MiB (11911 usable by CUDA) | 11674 MiB | 170 W (min 100 / max 190, **not changed**) |
| 1 | GPU-95162857-78ef-d2d0-b406-76a15f79b29c | 0000:65:00.0 | eVGA | 94.06.14.40.45 | 12288 MiB (11909) | 11655 MiB | 170 W |
| 2 | GPU-66116d9b-cacf-9621-036c-84cba60db284 | 0000:B3:00.0 | MSI (**new**) | 94.06.14.00.DF | 12288 MiB (11911) | 11162 MiB | 170 W |

Total 36 GiB nominal; each card exposes ≈ 11.6 GiB free to CUDA at idle (Xorg/driver overhead is highest on GPU2: 11162 MiB free).
GPU2 is a different board vendor and VBIOS; max SM clock 2100 MHz vs 2145 MHz on the eVGA cards.

## 2. PCIe, topology, P2P

| GPU | Link at load | Measured H2D / D2H (pinned, 512 MiB) | CPU root port |
|---|---|---|---|
| 0 | Gen3 **x16** (observed under load) | 8.14 / 8.64 GB/s | PCI domain bridge 0000:16 |
| 1 | Gen3 x16 (width x16 observed; Gen idles at Gen1 between bursts) | 8.82 / 8.61 GB/s | bridge 0000:64 |
| 2 | **x8** (width x8 observed at all times; max x16) | **6.25 / 6.70 GB/s** | bridge 0000:b2 |

* Concurrent H2D from all three GPUs: **18.6 GB/s aggregate** (≈ 6.2 GB/s per GPU, i.e. the host root complex / DMA path is shared, not 3 × 8.5).
* `nvidia-smi topo -m`: every GPU pair = **NODE** (separate PCIe host bridges inside one NUMA node, CPU affinity 0-19). There is no PCIe switch and no NVLink.
* **P2P: not supported between any pair** (`cudaDeviceCanAccessPeer` = 0 for all 6 directions). Device-to-device copies are staged through host memory: 3.8–4.3 GB/s, data verified (0 errors). GeForce 30-series on this platform offers no P2P, so tensor-split with peer access is not available (see J4).
* GPU2 runs at **x8 Gen3**. Likely cause (inferred, not confirmed in the board manual): the i9-9820X has 44 CPU PCIe lanes (16 + 16 + 8 = 40 for three GPUs). It could also be the slot being electrically x8; the user has not stated which slot is used. The measured consequence is ~25 % lower host↔GPU bandwidth on GPU2 (6.3–6.7 vs 8.1–8.8 GB/s). The PCIe Gen could only be sampled at idle for GPUs 1/2 (the benchmark tool loads one GPU at a time and the drivers drop to Gen1 when idle); the x8 width is reliable, Gen3 for GPU2 is inferred from the 6.3–6.7 GB/s throughput (Gen3 x8 ≈ 7.9 GB/s theoretical).

## 3. Integrity and correctness tests (acceptance: 0 errors)

Tool: `tools/gpu_integrity_check` (existing, from the previous server's concept; allocates ≈ 94–97 % of VRAM as several chunk layouts with 10 data patterns — all-0, all-1, 0xAA, 0x55, address, ~address, random, walking-1, walking-0, checker — verified twice, read-stability included).

| Test | Result |
|---|---|
| Solo GPU0, 60 passes, 256 MiB reserve, 1 s hold | 13508 GiB verified, **0 errors – PASS** |
| Solo GPU1, same | 13486 GiB verified, **0 errors – PASS** |
| Solo GPU2, same | 13508 GiB verified, **0 errors – PASS** |
| All three GPUs concurrently, 30 passes each, 256 MiB reserve | 6754 / 6743 / 6754 GiB verified, **0 errors – PASS** |
| CUDA compute (exact 64-bit LCG chain vs CPU; FP32 FMA chain vs CPU, 1e-3 tolerance), each GPU | **PASS** (0 mismatches) |
| PCIe transfer H2D/D2H round trip 512 MiB × 10 per GPU (device-side + host-side compare) | **PASS** (0 errors) |
| Peer copy via host staging, 6 directions | **PASS** (0 errors) |

(`tools/gpu_pcie_p2p_check.cu` is new for this phase.)
Covered VRAM per pass ≈ 11.3–11.5 GiB of ≈ 11.6 GiB free (the remainder is the CUDA context + 256 MiB reserve).

## 4. Thermal / power (software-measured, 1 s sampling; `power_thermal.csv`)

| Load | Max temp | Per-GPU power | GPU total |
|---|---|---|---|
| Idle | 39–41 °C | 6–19 W (GPU2 idles higher, ≈ 18–23 W, MSI board) | ≈ 35–50 W |
| Integrity solo | 60 / 60 / 65 °C (GPU0/1/2) | avg 46–54 W, peak ≤ 63 W | ≤ 98 W |
| Integrity ×3 concurrent | 66 / 66 / 55 °C | avg 91–95 W, peak ≤ 117 W | **peak 338 W** |
| LLM 3-GPU layer-split inference (J2 smoke / runs) | ≤ 68 °C | see J2 | peak ≈ 350 W |

* No thermal throttling: `clocks_throttle_reasons` only 0x1 (idle) / 0x0 observed; SM clock ≈ 1.86–1.97 GHz under load.
* GPU2 stayed the coolest (55 °C) in the concurrent test, GPU0/GPU1 (eVGA) reached 66 °C. All far below the 83 °C stop limit used by `tools/gpumon.py`.
* No power limit, clocks or voltage were changed.
* Software cannot read the PSU. The user confirmed: **850 W PSU, independent PCIe power cables per GPU, cooling/intake normal**. Estimated worst case (3 × 170 W + CPU ~165–250 W + system ~80 W ≈ 755–840 W) leaves little margin on an 850 W unit for a synthetic all-GPU + all-CPU stress; measured GPU-only peak during inference/integrity is ≈ 350 W, so real workloads sit well inside the limit. Recommendation: do **not** run a simultaneous all-core CPU burn + 3-GPU full-power test.

## 5. Errors

* `journalctl -k` / `dmesg`: **0** `NVRM: Xid`, **0** PCIe AER messages, no GPU fell off the bus during or after all tests (checked by `gpumon.py` every 10 s and at exit: `new_xid_aer = 0` in every row).
* Caveat: the firmware reports `_OSC: platform does not support [AER …]`, so the kernel may not receive PCIe AER events on this board. Absence of AER lines is therefore weaker evidence than absence of Xid; link-level correctness is covered by the data-transfer tests above.

## 6. Items for the user (cannot be verified by software)

| Item | Status |
|---|---|
| PSU rating | 850 W (reported by user); model / 80+ grade / age not given |
| PCIe power cabling | independent cables per GPU (reported by user) |
| Cooling | reported OK; measured ≤ 68 °C under inference |
| Which physical slot GPU2 uses and whether the x8 is slot-electrical | **not provided** — if GPU2 is in an x16-electrical slot, re-seat and re-test (it would raise its 6.3 GB/s to ≈ 8.5 GB/s) |

## 7. Deviations / notes

* Service on 8090 was stopped for testing (user approved); it will be restored at the end of the stage.
* Integrity test used `reserve=256 MiB`; larger coverage than the previous 512 MiB default.
* No limitation prevents Phase J2/J3.

Rollback: nothing system-level was modified in J1 (new files only: `tools/gpumon.py`, `tools/gpu_pcie_p2p_check{,.cu}`, `results/phase_j/`, `logs/phase_j/`).
