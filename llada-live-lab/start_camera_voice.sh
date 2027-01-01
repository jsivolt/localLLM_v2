#!/usr/bin/env bash
# Start the camera <-> LLaDA half-duplex voice bridge. Usage: ./start_camera_voice.sh [run_camera_voice args...]
# Starts the LLaDA web runtime on 127.0.0.1:18884 (GPU 0) if it is not running. Loopback only. Full duplex is never enabled.
set -euo pipefail
LAB="$(cd "$(dirname "$0")" && pwd)"; cd "$LAB"; mkdir -p .run results/a64
if ! ss -ltn | grep -q '127.0.0.1:18884 '; then
  setsid ./run_web.sh 0 18884 > .run/llada_web.log 2>&1 & echo $! > .run/llada_web.pid
  for _ in $(seq 1 120); do ss -ltn | grep -q '127.0.0.1:18884 ' && break; sleep 2; done
fi
. ./env.sh
exec python -W ignore -m camera_audio_bridge.run_camera_voice "$@"
