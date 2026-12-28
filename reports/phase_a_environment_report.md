# Phase A — Environment and Hardware Validation

Date: 2026-12-25 · Host: `AI-06` · All values below were measured on this host unless marked otherwise.

## 1. Platform

| Item | Value |
|---|---|
| OS | Ubuntu 22.04.5 LTS, kernel 6.8.0-163-generic |
| CPU | Intel Core i9-9820X (Skylake-X, stepping 4), 10C/20T, base 3.3 GHz, max 4.2 GHz, 1 socket / 1 NUMA node |
| Caches | L1d 320 KiB, L2 10 MiB, L3 16.5 MiB |
| ISA (relevant) | SSE4.2, AVX, AVX2, FMA, F16C, BMI2, AVX-512 F/DQ/CD/BW/VL (no AVX-VNNI, no AVX512-VNNI) |
| CPU governor | `powersave` (intel_pstate active, turbo enabled). Not changed (needs root; out of scope) |
| RAM | 62 GiB (59 GiB available), swap 2 GiB `/swapfile`, swappiness 60 |
| GPU driver | NVIDIA 595.112.07 (apt `nvidia-driver-595`), driver-reported CUDA 13.2 |
| CUDA Toolkit | **None was installed.** nvcc 13.0.88 + cudart/cublas 13.x installed **user-space** in `tools/cuda-13.0` (see Phase B) |
| Compiler / CMake | gcc 11.4.0, cmake 3.22.1 |
| Root access | none (`sudo` needs a password) — no system-wide change was made on this host |

## 2. GPUs

| | GPU0 | GPU1 |
|---|---|---|
| Model | GeForce RTX 3060 (GA106, sm_86) | GeForce RTX 3060 (GA106, sm_86) |
| UUID | `GPU-b74d683a-09bd-1e5a-cf15-65e27a12708e` | `GPU-95162857-78ef-d2d0-b406-76a15f79b29c` |
| PCI Bus ID | `0000:17:00.0` | `0000:65:00.0` |
| VRAM | 12288 MiB nominal; 11911 MiB usable (CUDA) | 12288 MiB nominal; 11904 MiB usable (CUDA) |
| VBIOS | 94.06.14.40.45 | 94.06.14.40.45 |
| PCIe | max Gen3 x16; **Gen3 x16 under load** (idles at Gen1 for power saving) | max Gen3 x16; Gen3 x16 under load |
| Power limit / max SM clock | 170 W / 2145 MHz (stock, untouched) | same |
| Desktop usage | Xorg 4 MiB | Xorg + gnome-shell ≈ 60 MiB (display attached to GPU1) |

Topology (`nvidia-smi topo -m`): `GPU0 <-> GPU1 = NODE` (traverses PCIe host bridges within one NUMA node).
P2P (`nvidia-smi topo -p2p r`): **CNS – "Chipset not supported"**, i.e. no peer-to-peer; inter-GPU traffic is staged through host memory.
Both GPUs are x16 Gen3, each ≈ 15.75 GB/s theoretical to host.

## 3. Memory and storage performance

OpenMP STREAM-like test (`tools/membw.c`, quiet system, 2 GiB arrays; `logs/membw.log`):

| Threads | 1 | 2 | 4 | 6 | 8 | 10 | 20 |
|---|---|---|---|---|---|---|---|
| Triad GB/s | 14.6 | 20.1 | 22.0 | 21.9 | 21.8 | 21.6 | 21.3 |

**Peak ≈ 22 GB/s.** A quad-channel DDR4-2666 i9-9820X should reach 60–85 GB/s; 22 GB/s equals the theoretical peak of *one* DDR4-2666 channel (21.3 GB/s). The DIMM population cannot be read without root (`dmidecode`/DMI table is root-only), so **channel count and DIMM speed are NOT VERIFIED — "effectively single-channel" is an inference from bandwidth.** This is the main host bottleneck for any weights that stay in system RAM.

SSD: WD Blue SN5000 1 TB NVMe (non-rotational), ext4 on `/dev/nvme0n1p2`, 836 GB free of 916 GB.
Direct-I/O sequential read (`dd iflag=direct`): **2.0–2.8 GB/s** (shard 2: 2.8 GB/s, shard 1: 2.0 GB/s).

## 4. Existing software and services

* Ollama: not installed. llama.cpp: none present. Existing GGUF files: none (nothing to reuse → model downloaded in Phase B).
* `gpu_integrity_check.cu` from the previous server was **not available** on this host; a new implementation was written (`tools/gpu_integrity_check.cu`, see below).
* Listening ports (not touched): 22, 53, 631, 9993 (ZeroTier), 16959/18789/18791/18792/37253/37293/46641/6800 (loopback apps incl. openclaw-gateway). **Port 8090 is free**; the benchmark server uses 8091 on loopback only.

## 5. VRAM integrity test (both GPUs)

Tool: `tools/gpu_integrity_check.cu` (nvcc, sm_86). Per pass it allocates all free VRAM minus a 64 MiB reserve (97.8–98.4 % of total VRAM; 11.64–11.72 GiB per GPU) using one of five buffer layouts (64 MiB, 256 MiB, 1 GiB, 2 GiB chunks, and one single maximal allocation), then for each of 10 data patterns (all-0, all-1, 0xAA, 0x55, address-as-data, inverted address, pseudo-random, walking-1, walking-0, 32-bit checkerboard) writes the full memory, verifies it **twice** on-device with atomic error counting, plus a host read-back spot check of a 64 MiB window.

| Run | GPU0 | GPU1 |
|---|---|---|
| Main: 30 passes (6 per layout), both GPUs concurrently | **0 errors**, 6866.6 GiB verified | **0 errors**, 6819.1 GiB verified |
| Retention: 5 passes, 5 s hold between write and verify, both concurrently | **0 errors**, 1144.4 GiB verified | **0 errors**, 1136.5 GiB verified |

Logs: `logs/vram_gpu{0,1}.log`, `logs/vram_gpu{0,1}_retention.log`. Acceptance criterion (0 data errors): **PASS on both GPUs**. Dual-GPU deployment was therefore allowed to proceed.

Limits of this test: it covers ≈98 % of VRAM (the remainder is held by the driver/Xorg), it does not stress thermals beyond the short runs (≈57 °C observed), and it cannot detect faults that only appear at other temperatures/power states.

## 6. Observations affecting later phases

1. Dual 3060s have no P2P, so layer split (pipelined, small activations) is expected to beat tensor/row split.
2. Host RAM bandwidth (~22 GB/s) is ~8–16× below GPU memory bandwidth (360 GB/s per 3060); anything computed from system RAM (expert overflow) will be slow → maximise weights resident in VRAM.
3. The 20 hardware threads share one memory channel's bandwidth; more than ~4–6 CPU threads cannot add memory throughput (to be confirmed in Phase E).
4. Display is attached to GPU1 (~60 MiB used) — negligible.
