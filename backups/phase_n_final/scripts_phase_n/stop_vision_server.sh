#!/usr/bin/env bash
# Stop a vision instance started by scripts/start_vision_server.sh [tag]. Never touches run/llama-server.pid (production).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="${1:-default}"; PIDFILE="$ROOT/run/vision-$TAG.pid"
[[ -f "$PIDFILE" ]] || { echo "no pid file for tag '$TAG'"; exit 0; }
PID="$(cat "$PIDFILE")"
if kill -0 "$PID" 2>/dev/null; then kill "$PID"; for _ in $(seq 1 60); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
  kill -0 "$PID" 2>/dev/null && kill -9 "$PID"; fi
rm -f "$PIDFILE"; echo "stopped vision instance '$TAG'"
