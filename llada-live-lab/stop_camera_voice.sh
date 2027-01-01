#!/usr/bin/env bash
# Stop the bridge gracefully (SIGTERM -> closes LLaDA session, stops ONLY the camera stream this bridge started).
# Usage: ./stop_camera_voice.sh [--with-llada]   (LLaDA runtime is left running unless --with-llada is given)
LAB="$(cd "$(dirname "$0")" && pwd)"
if [ -f "$LAB/.run/camera_voice.pid" ]; then
  pid=$(cat "$LAB/.run/camera_voice.pid")
  if kill -0 "$pid" 2>/dev/null; then kill -TERM "$pid"; for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done; fi
  rm -f "$LAB/.run/camera_voice.pid"
fi
if [ "${1:-}" = "--with-llada" ] && [ -f "$LAB/.run/llada_web.pid" ]; then kill -TERM "$(cat "$LAB/.run/llada_web.pid")" 2>/dev/null; rm -f "$LAB/.run/llada_web.pid"; fi
echo stopped
