#!/usr/bin/env bash
# Start the LLaDA3.0-Live web demo on loopback only. Usage: ./run_web.sh [GPU_INDEX] [PORT]
set -euo pipefail
. "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=${1:-0} HF_HUB_OFFLINE=1
exec python "$LAB/repo/gguf/run.py" --model-root "$GGUF_ROOT" --profile Q4_K_M --audio-profile original \
  --talker-profile Q5_0 --context 131072 --web --port "${2:-18884}"
