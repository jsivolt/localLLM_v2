#!/usr/bin/env bash
# Stop the service started by start_inference.sh (only the PID recorded in run/llama-server.pid).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIDFILE="$ROOT/run/llama-server.pid"
PORT="${PORT:-8090}"

if [[ ! -f "$PIDFILE" ]]; then
  echo "No pid file; service not started by these scripts."
  exit 0
fi
PID="$(cat "$PIDFILE")"
if kill -0 "$PID" 2>/dev/null; then
  # Only signal the process if it really is our llama-server.
  if ! tr '\0' ' ' < "/proc/$PID/cmdline" | grep -q "llama-server"; then
    echo "pid $PID is not llama-server; refusing to kill" >&2
    rm -f "$PIDFILE"
    exit 1
  fi
  kill "$PID"
  for _ in $(seq 1 30); do
    kill -0 "$PID" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "$PID" 2>/dev/null; then
    echo "Still running after 30 s, sending SIGKILL"
    kill -9 "$PID"
  fi
fi
rm -f "$PIDFILE" "$ROOT/run/profile"
if ss -ltn "( sport = :$PORT )" 2>/dev/null | grep -q LISTEN; then
  echo "WARNING: port $PORT still listening" >&2
  exit 1
fi
echo "Stopped (port $PORT free)."
