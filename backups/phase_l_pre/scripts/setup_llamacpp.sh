#!/usr/bin/env bash
# Reproducible setup for Qwen4-35B-A3B Q4_K_M on llama.cpp (no root required).
# Everything is installed under $ROOT; nothing system-wide is modified.
# Rollback: rm -rf $ROOT/tools/cuda-13.0 $ROOT/llama.cpp $ROOT/models
set -euo pipefail

ROOT="${ROOT:-/home/sihot/localLLM_v2}"
COMMIT=22089e2be17c78565b3a63f3d3a2285ff008f83e
CUDA_VER=13.0.2                      # driver 595.x supports CUDA <= 13.2
CUDA_DIR="$ROOT/tools/cuda-13.0"
REDIST="https://developer.download.nvidia.com/compute/cuda/redist"
HF="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M"
declare -A SHA=(
  [Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf]=d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433
  [Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf]=419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
)

mkdir -p "$ROOT"/{tools,models,logs,data}

# 1) CUDA toolkit pieces (nvcc, cudart, cccl, cublas, nvml headers) from NVIDIA redistributables
if [ ! -x "$CUDA_DIR/bin/nvcc" ]; then
  cd "$ROOT/tools"
  curl -fsSL -o redist.json "$REDIST/redistrib_${CUDA_VER}.json"
  mkdir -p redist_dl "$CUDA_DIR"
  python3 - <<'PY' > redist_dl/list.txt
import json
d = json.load(open('redist.json'))
for k in ['cuda_nvcc','cuda_cudart','cuda_cccl','libcublas','cuda_crt','libnvvm','libnvptxcompiler',
          'cuda_profiler_api','cuda_cuobjdump','cuda_nvdisasm','libnvjitlink','cuda_culibos','cuda_nvml_dev']:
    p = d[k]['linux-x86_64']; print(p['relative_path'], p['sha256'])
PY
  while read -r p s; do
    f="redist_dl/$(basename "$p")"
    curl -fL -C - -sS -o "$f" "$REDIST/$p"
    echo "$s  $f" | sha256sum -c -
    tar -xJf "$f" -C "$CUDA_DIR" --strip-components=1
  done < redist_dl/list.txt
  ln -sfn lib "$CUDA_DIR/lib64"
fi
export CUDA_HOME="$CUDA_DIR" PATH="$CUDA_DIR/bin:$PATH" LD_LIBRARY_PATH="$CUDA_DIR/lib:${LD_LIBRARY_PATH:-}"

# 2) llama.cpp at the validated commit
if [ ! -d "$ROOT/llama.cpp/.git" ]; then
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git "$ROOT/llama.cpp"
fi
cd "$ROOT/llama.cpp"
git checkout -q "$COMMIT"
cmake -B build -DGGML_CUDA=ON -DGGML_NATIVE=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release \
  -DCUDAToolkit_ROOT="$CUDA_HOME" -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DCMAKE_BUILD_RPATH="$CUDA_HOME/lib" -DCMAKE_INSTALL_RPATH="$CUDA_HOME/lib"
cmake --build build --config Release -j "$(nproc)"

# 3) Model (only Qwen4-35B-A3B UD-Q4_K_M, 2 shards); resumable, reuses existing files
cd "$ROOT/models"
for f in "${!SHA[@]}"; do
  [ -f "$f" ] && echo "${SHA[$f]}  $f" | sha256sum -c --status - 2>/dev/null && { echo "$f ok (reused)"; continue; }
  curl -fL -C - -sS -o "$f" "$HF/$f"
  echo "${SHA[$f]}  $f" | sha256sum -c -
done
echo "setup complete: $("$ROOT/llama.cpp/build/bin/llama-server" --version 2>&1 | head -1)"
