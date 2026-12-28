# Phase L1 — Environment & Vision Compatibility Audit

Date: 2026-12-26 · Host AI-06 · all values re-detected in this phase (nothing copied from earlier reports).

## 1. Hardware / OS (re-detected)

| Item | Value |
|---|---|
| CPU | Intel Core i9-9820X, 10C/20T, L3 16.5 MiB |
| RAM | 62 GiB total (59 GiB available at start), DDR4 quad channel (Phase I: STREAM Triad 44 GB/s) |
| Board | ASUS TUF X299 MARK 2 (unchanged since Phase I) |
| GPUs | 3 × GeForce RTX 3060, **12288 MiB each** (36 GiB total) |
| GPU PCI / UUID | GPU0 `17:00.0` GPU-b74d683a… · GPU1 `65:00.0` GPU-95162857… · GPU2 `B3:00.0` GPU-66116d9b… |
| PCIe | GPU0 x16, GPU1 x16, **GPU2 x8** (x8 width observed at all times; Gen3 inferred from measured 6.3–6.7 GB/s, idle Gen1 is link power-saving), see Phase J1 |
| Topology | `nvidia-smi topo -m`: all pairs `NODE` (traffic crosses the PCIe host bridge, host-staged copies) |
| Driver / CUDA | NVIDIA 595.112.07, driver-reported CUDA 13.2; CUDA 13.0 runtime libs in `tools/cuda-13.0` (no system `nvcc`) |
| OS / kernel | Ubuntu 22.04, kernel 6.8.0-163-generic, up 11 h 25 min at audit time |
| Disk | NVMe `/dev/nvme0n1p2`, 916 GB, **798 GB free** |
| GPU state at audit | 15 / 32 / 15 MiB used, i.e. all GPUs idle |

## 2. Inference engine

| Item | Value |
|---|---|
| llama.cpp | `llama-server --version`: `1.2.0-dev (build 13494, commit 22089e2be)` — the pinned commit, **unchanged** |
| Build flags (CMakeCache) | `GGML_CUDA=ON`, `GGML_NATIVE=ON`, `CMAKE_CUDA_ARCHITECTURES=86`, `CMAKE_BUILD_TYPE=Release`, `MTMD_VIDEO=ON` |
| libmtmd | **present and linked**: `libmtmd.so.1.2.0`, `llama-mtmd-cli`; `ldd llama-server` → `libllama-server-impl.so → libmtmd.so.1` |
| `llama-server --help` | `--mmproj`, `--mmproj-offload`, `-mmdev`, `--image-min/max-tokens`, `--mtmd-batch-max-tokens`, `--video-fps`, `--video-timestamp-interval`, `--video-ffmpeg-dir`, `--media-path` all present |
| `/props` modalities (after mmproj load) | `vision: true, video: true, audio: false` |

Note: `CMakeCache.txt` still lists `LLAMA_BUILD_MTMD:BOOL=OFF`, but the binaries in `build/bin` were produced with libmtmd (the object files, `libmtmd.so` and the `--mmproj` flags prove it). **Conclusion: the existing build already has vision; no second build was needed, nothing was recompiled, no executable was overwritten.**

## 3. Model

| Item | Value |
|---|---|
| Files | `models/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf` (2 shards, not re-downloaded; SHA256SUMS present from Phase B) |
| `general.architecture` | `qwen4exp`, 41 blocks, embedding 2048, 256 experts, `nextn_predict_layers = 1` (MTP), `context_length = 1048576` |
| PLE | `qwen4exp.ple.layers=[1]`, `ple.image_token_id = 248056` (the LLM side already defines an image token) |
| Allocation (3 GPU, f16 KV, 32K) | CUDA0 7581 MiB · CUDA1 6640 MiB · CUDA2 7436 MiB model buffers, CUDA_Host 333 MiB (token_embd), **CPU_Mapped 10987 MiB = PLE lazy mmap** |
| MTP | `--spec-type draft-mtp` available (Phase F/J); kept **off** for the initial vision tests |

## 4. Multimodal architecture compatibility

`models/mmproj/mmproj-F16.gguf` metadata (read with `tools/gguf_meta.py`):

| Key | Value |
|---|---|
| `general.architecture` / type | `clip` / `mmproj` |
| `clip.projector_type` | `qwen3vl_merger` (implemented by this llama.cpp: `tools/mtmd/models/qwen3vl.cpp`) |
| Vision tower | 27 layers, width 1152, 16 heads, FFN 4304, patch 16, spatial merge 2, `image_size` 768 |
| `clip.vision.projection_dim` | **2048 = `qwen4exp.embedding_length`** → projector output matches the LLM hidden size |
| Weights | F16, 334 tensors, "model size 857.60 MiB" |

Verified functionally, not just by metadata: server loads model + mmproj, the canary image request returns the correct answer, and all L3 tests pass (see L3).

## 5. Current production state and backups

* At audit start **no `llama-server` was running** (stale `run/llama-server.pid` = 282810, process dead; last log write 14:02). Port 8090 was free. GPUs were idle, so no production service had to be stopped for any L-phase test; the production port 8090 was never touched, and nothing was started on it.
* Backups (`backups/phase_l_pre/`): `optimal_config.json`, `optimal_config.phase_j.json`, `opencode_config.json`, `scripts/`, `run/`.
* Production configs and scripts were not modified. New files only: `scripts/start_vision_server.sh`, `scripts/stop_vision_server.sh`, `scripts/vision_canary.py`, `tools/l_*.py`, `models/mmproj/`, `data/phase_l/`.

## 6. Environment additions (user-site only, reversible)

`pip install --user numpy av imageio-ffmpeg static-ffmpeg` (frame extraction, video generation; `static-ffmpeg` downloaded ffmpeg/ffprobe 8.0 into `~/.local/lib/python3.10/site-packages/static_ffmpeg/`). Rollback: `pip uninstall numpy av imageio-ffmpeg static-ffmpeg`. No sudo/apt changes.

## 7. Verdict

| Requirement | Status |
|---|---|
| libmtmd support | **YES** (already built in) |
| mmproj support | **YES** (`--mmproj`, GPU/CPU placement, token limits) |
| Qwen4 multimodal compatibility | **YES** (`qwen3vl_merger` projector, dim 2048 matches) |
| Native video input | **YES** (needs `ffmpeg`/`ffprobe`; none installed system-wide → `--video-ffmpeg-dir`) |
| Rebuild needed | **NO** |
