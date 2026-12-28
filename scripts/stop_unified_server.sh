#!/usr/bin/env bash
# Stop the unified server started by scripts/start_unified_server.sh (TAG env, default "unified"). Never touches run/llama-server.pid (production).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="${TAG:-${1:-unified}}"; PIDFILE="$ROOT/run/$TAG.pid"
[[ -f "$PIDFILE" ]] || { echo "no pid file for '$TAG'"; exit 0; }
PID="$(cat "$PIDFILE")"
if kill -0 "$PID" 2>/dev/null; then kill "$PID"; for _ in $(seq 1 60); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
  kill -0 "$PID" 2>/dev/null && kill -9 "$PID"; fi
rm -f "$PIDFILE"; echo "stopped unified server '$TAG'"
