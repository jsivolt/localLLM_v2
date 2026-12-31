# Environment Report (Phase A1)

Audit date: 2026-12-31 (host `AI-06`). Read-only audit; nothing was modified.

## Hardware / OS

| Item | Value |
|---|---|
| OS | Ubuntu 22.04 (kernel 6.8.0-163-generic, x86_64) |
| CPU | Intel Core i9-9820X @ 3.30 GHz, 20 logical CPUs |
| RAM | 62 GiB total, ~57 GiB free; swap 2 GiB |
| Disk | `/` NVMe 916 GB, 782 GB free (87 GB used) |
| Audio devices | none (`arecord -l`: no sound cards) – headless; browser mic not available on this host |

## GPUs

| GPU | Model | VRAM | Used at audit | Util | Bus ID |
|---|---|---|---|---|---|
| 0 | RTX 3060 | 12 GiB (11911 MiB usable) | 15 MiB (Xorg) | 0 % | 17:00.0 |
| 1 | RTX 3060 | 12 GiB | 88 MiB (Xorg + gnome-shell) | 0 % | 65:00.0 |
| 2 | RTX 3060 | 12 GiB | 15 MiB (Xorg) | 0 % | B3:00.0 |

PCIe topology (`nvidia-smi topo -m`): every GPU pair is `NODE` (via PCIe host bridges, same NUMA node 0, CPU affinity 0-19). No NVLink / P2P fast path.

## Software

| Item | Value |
|---|---|
| NVIDIA driver | 595.112.07 (reports CUDA 13.2) – **not touched** |
| System CUDA toolkit | none installed system-wide (`nvcc` not on PATH, no `/usr/local/cuda*`) |
| Existing repo-local CUDA | `/home/sihot/localLLM_v2/tools/cuda-13.0` (nvcc 13.0.88) – used **read-only** as compiler for the lab build; not modified |
| System Python | 3.10.12 (official runtime needs 3.12 → installed user-space 3.12.16 via `uv`) |
| CMake / Ninja / Git / GCC | 3.22.1 / 1.10.1 / 2.34.1 / 11.4.0 |
| uv | `~/.local/bin/uv` |
| Network | GitHub and Hugging Face reachable |

## Running services

* No `llama-server`, Qwen4 or AI Camera process was running at audit time (no GPU compute processes; only Xorg/gnome-shell graphics contexts).
* Listening ports seen: 22, 631, 6800, 9993, 18789/18791/18792 (`openclaw-gateway`, loopback), several VS Code loopback ports. **18884 (demo default) and 18885 free.**
* Existing project `~/localLLM_v2` (llama.cpp, models, inference_gateway) was not modified.

## Experiment GPU selection

All three GPUs were idle. **GPU 0** selected for single-GPU experiments (`CUDA_VISIBLE_DEVICES=0`); GPUs 1–2 remain free for the dual-GPU test. Because no production service is running now, there is no conflict; if Qwen4 / AI Camera are started later they should be pinned to GPUs 1/2 while the lab stays on GPU 0.
