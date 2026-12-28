#!/usr/bin/env bash
# Stop the gateway started by start_gateway.sh (kills by recorded PID only).
cd "$(dirname "$0")/.."
TAG=${GW_TAG:-gateway}
[ -f "run/$TAG.pid" ] || { echo "no pid file"; exit 0; }
PID=$(cat "run/$TAG.pid")
if kill -0 "$PID" 2>/dev/null; then
  kill "$PID"; for i in $(seq 1 20); do kill -0 "$PID" 2>/dev/null || break; sleep 0.5; done
  kill -0 "$PID" 2>/dev/null && kill -9 "$PID"
  echo "gateway stopped (pid $PID)"
else echo "gateway not running"; fi
rm -f "run/$TAG.pid"
