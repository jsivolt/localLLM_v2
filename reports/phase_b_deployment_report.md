# Phase B — Model and llama.cpp Deployment

## Model (only this model was downloaded)
- Repo: `unsloth/Qwen4-35B-A3B-GGUF`, quantization `UD-Q4_K_M` (2 shards: 23.66 GB + 11.52 GB, total 32.76 GiB).
- SHA256 of both shards verified against the Hugging Face LFS hashes (`models/SHA256SUMS`, both OK).
- No other quantization or LLM was downloaded. No pre-existing GGUF files existed on this host.
- Metadata (from `llama-server -lv 4` log): arch `qwen4exp`, 56.4 B params, 40 layers + 1 NextN/MTP layer (blk.40),
  256 experts / 8 active, hybrid linear + full attention (full attention every 4th layer), n_ctx_train 1,048,576.

## llama.cpp
- Commit `22089e2be17c78565b3a63f3d3a2285ff008f83e` (build 13494), cloned to `llama.cpp/`.
- CMake flags: `GGML_CUDA=ON GGML_NATIVE=ON CMAKE_CUDA_ARCHITECTURES=86 CMAKE_BUILD_TYPE=Release`,
  plus `-DLLAMA_BUILD_TESTS=OFF` and a build RPATH to the user-space CUDA libs.
- Driver 595.112.07 supports CUDA 13.x. No root is available, so CUDA Toolkit 13.0 (nvcc 13.0.88, cudart, cccl, cublas 13.1,
  nvvm, nvml_dev) was installed in user space from NVIDIA redistributable tarballs (sha256 verified) into `tools/cuda-13.0`.
  Nothing was installed system-wide.
- Reproducible script: `scripts/setup_llamacpp.sh` (NOT executed end-to-end as one script; the steps were run manually).

## Feature validation (all verified by actual runs)
| Feature | Result |
|---|---|
| Qwen4 architecture (`qwen4exp`) | PASS — loads and generates correctly |
| PLE lazy loading | PASS — `per_layer_token_embd.weight` (10,986 MiB) is "lazy read enabled" by default (`-lzm auto`), stays CPU_Mapped; RSS stays small (7–10 GiB on dual GPU) |
| MTP | PASS — `--spec-type draft-mtp` loads blk.40; without it the tensor is reported unused. Performance evaluated in Phase F |
| Flash Attention | PASS — enabled by default, used in all benchmarks |
| KV cache quantization | PASS — `-ctk/-ctv q8_0` works with FA; q4_0 evaluated in Phase G |
| OpenAI-compatible API | PASS — `/v1/chat/completions`, `/v1/models`, `/props`, `/health` |
| Jinja chat template | PASS — `--jinja`; supports reasoning_effort low/high/xhigh, rejects minimal/medium/max |
| Thinking | On by default, `reasoning_content` separated; `chat_template_kwargs.enable_thinking=false` disables |
| Tool calling | PASS — tool call emitted and tool-result round trip answered correctly |

## Memory layout observed (dual GPU, layer split, default `-ngl auto`)
- Backbone ≈ 21.5 GiB: GPU0 9,956 MiB + GPU1 9,804 MiB + pinned host (CUDA_Host) 2,230 MiB.
- PLE 10,986 MiB stays memory-mapped on the host (lazy).
- KV cache at 16K: 160+40 MiB per GPU (tiny, because only 1/4 of layers use full attention); compute buffers ≈ 486/502 MiB per GPU at `-ub 2048`.
- Model load ≈ 12 s with warm page cache.

## Changes / rollback
- `llama.cpp/`, `models/`, `tools/cuda-13.0` are all inside `/home/sihot/localLLM_v2`; rollback = delete the directory.
- No existing services were touched; no system packages, drivers, GPU clocks/power or BIOS settings changed.
