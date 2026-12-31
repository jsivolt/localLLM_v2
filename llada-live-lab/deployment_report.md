# Deployment Report (Phase A2)

Lab directory: `localLLM_v2/llada-live-lab/` (self-contained, own `.gitignore`; no production file was changed; `~/llada-live-lab` is a symlink to it).

## Pinned revisions

| Item | Revision |
|---|---|
| `inclusionAI/LLaDA3.0-Live` (code) | `4b77a081c4961773ef9ccb68ee59fcdae41bf46e` (cloned to `repo/`, main at deployment time) |
| llama.cpp (separate clone `llama.cpp-live/`) | `cf8334daa97a30a5ec5bae9c16469afbf5999e58` (the commit the cookbook pins, detached) |
| `inclusionAI/LLaDA3.0-Live-GUFF` (weights) | `01f2a8997a00788e06c1956914a6765f5474a80c` |

The existing `~/localLLM_v2/llama.cpp` was **not** used or modified; the lab has its own pinned llama.cpp clone.

## Isolation

* Python 3.12.16 installed user-space by `uv` (system Python 3.10 untouched); venv `.venv-gguf`. Packages: `gguf/requirements.txt` (numpy 1.26.4, scipy, tokenizers, soundfile, websockets, …) + `huggingface_hub`; test-input TTS (`piper-tts` + helper deps) was added only to generate test WAVs. No PyTorch / Transformers needed.
* CUDA: no system toolkit. Compiled with the **existing repo-local** `~/localLLM_v2/tools/cuda-13.0/bin/nvcc` (read-only use, via `CMAKE_CUDA_COMPILER` and `LD_LIBRARY_PATH` in `env.sh`). Driver unchanged (595.112.07).
* GPU selection by `CUDA_VISIBLE_DEVICES` (GPU 0 for single GPU; 0,1 for dual).
* Environment is captured in `env.sh`; launcher `run_web.sh`.

## Code / dependency review

* Inference path = llama.cpp (Thinker, AR greedy) + native GGML graphs (audio encoder/projector, Talker, waveform decoder) in `gguf/live.cpp`, `speech.cpp`; Python only for protocol/tokenizer/log-mel/audio I/O.
* Model loading: `gguf/run.py` → `placement.py` (single-accelerator planner) → `session.Thinker` / `speech.Talker`; weights read from `GGUF_ROOT` only. No remote code execution or network access at inference (`HF_HUB_OFFLINE=1` set).
* Web demo (`hf/serve_web.py`) binds `127.0.0.1` only, checks `Host`/`Origin`, single caller, `delegation_mode` `preview`|`disabled` only (no automatic delegation).
* Runtime supports **one** llama.cpp device (`--device`) plus one speech device (`--audio-device`, encoder+Talker together). No tensor-split / multi-GPU Thinker option exists in `live.cpp`/`run.py`.

## Build

```
cmake -G Ninja -S gguf -B gguf/build -DLLAMA_CPP=$LLAMA_CPP -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc
cmake --build gguf/build --target live -j8      # 262 steps, 7m40s
```
`CMAKE_CUDA_ARCHITECTURES=86` (RTX 3060) instead of `native`. Result: `gguf/liblive.so`. `python gguf/test_ggml.py` (9 tests) and `python gguf/test_startup.py` (6 tests): **OK**.

## Downloaded components (12 GB on disk incl. fallbacks)

| Component | File | Size | Role |
|---|---|---:|---|
| Thinker | `LLaDA3.0-Live-Thinker-Q4_K_M.gguf` | 5.22 GB | primary |
| Audio encoder | `thinker/audio.gguf` (original) | 1.29 GB | primary |
| Talker | `talker/talker-Q5_0.gguf` | 2.83 GB | primary |
| Audio encoder Q8_0 | `thinker/audio-Q8_0.gguf` | 0.70 GB | official compact fallback |
| Talker Q4_0_MTP | `talker/talker-Q4_0_MTP.gguf` | 2.14 GB | official compact fallback |
| configs/tokenizers/chat template | `thinker/*`, `talker/*` | small | — |

Note: the first multi-pattern `hf download --include` skipped the root Thinker file; it was fetched separately at the same revision.

## Deviations / notes

* Default `--context 8192` ends a call after ~400 chunks (~2.7 min, “Context exhausted”); the 30-min tests use `--context 131072` (KV cache 864 MiB, +~1 GB VRAM reserve). See `realtime_validation.md`.
* Test speech comes from local Piper TTS voices (`en_US-lessac-medium`, `zh_CN-huayan-medium`), not from a human microphone.
