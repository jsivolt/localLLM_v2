#!/usr/bin/env bash
# Start the Qwen4-35B-A3B llama.cpp OpenAI-compatible service.
# usage: scripts/start_inference.sh [profile]      profile: agent (default) | speed | long_context | single_gpu
# env:   PORT (default 8090)  HOST (default 0.0.0.0; use 127.0.0.1 for local-only)  CANARY=0 to skip the startup canary
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE="${1:-agent}"
PORT="${PORT:-8090}"
HOST="${HOST:-0.0.0.0}"
CFG="${CFG:-$ROOT/configs/optimal_config.json}"   # CFG=<file> selects another profile file (e.g. configs/optimal_config.phase_j.json)
RUN="$ROOT/run"
KEYFILE="$ROOT/configs/api_key"
PIDFILE="$RUN/llama-server.pid"
LOG="$ROOT/logs/service_${PROFILE}.log"
BIN="$ROOT/llama.cpp/build/bin/llama-server"

mkdir -p "$RUN" "$ROOT/logs"
export LD_LIBRARY_PATH="$ROOT/tools/cuda-13.0/lib:$ROOT/llama.cpp/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "ERROR: service already running (pid $(cat "$PIDFILE")). Run scripts/stop_inference.sh first." >&2
  exit 1
fi
if ss -ltn "( sport = :$PORT )" 2>/dev/null | grep -q LISTEN; then
  echo "ERROR: port $PORT is already in use by another process; choose another with PORT=<n>." >&2
  exit 1
fi

# API key is mandatory: generate one (mode 600) on first start.
if [[ ! -s "$KEYFILE" ]]; then
  umask 077
  python3 -c 'import secrets;print("sk-local-"+secrets.token_hex(24))' > "$KEYFILE"
  echo "Generated new API key in $KEYFILE"
fi
chmod 600 "$KEYFILE"

# Profile arguments come from configs/optimal_config.json (single source of truth).
mapfile -t ARGS < <(python3 - "$CFG" "$PROFILE" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
p = cfg["profiles"].get(sys.argv[2])
if p is None:
    sys.exit("unknown profile %r; available: %s" % (sys.argv[2], ", ".join(cfg["profiles"])))
print("\n".join(p["server_args"]))
PY
)

echo "Starting profile '$PROFILE' on $HOST:$PORT (log: $LOG)"
setsid nohup "$BIN" "${ARGS[@]}" --host "$HOST" --port "$PORT" --api-key-file "$KEYFILE" \
  --jinja --no-webui >"$LOG" 2>&1 < /dev/null &
echo $! > "$PIDFILE"
echo "$PROFILE" > "$RUN/profile"

# Wait for readiness (model load ~10-15 s with warm page cache, longer when cold).
for i in $(seq 1 300); do
  if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "ERROR: server exited during startup; see $LOG" >&2
    tail -n 15 "$LOG" >&2
    rm -f "$PIDFILE"
    exit 1
  fi
  if curl -fs -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "Server healthy after ~$((i*2)) s (pid $(cat "$PIDFILE"))."
    break
  fi
  sleep 2
  if [[ $i -eq 300 ]]; then echo "ERROR: timeout waiting for health" >&2; exit 1; fi
done

if [[ "${CANARY:-1}" == "1" ]]; then
  if ! python3 "$ROOT/scripts/canary.py" --port "$PORT" --key-file "$KEYFILE"; then
    echo "ERROR: startup correctness canary FAILED; stopping service." >&2
    "$ROOT/scripts/stop_inference.sh" || true
    exit 2
  fi
fi
echo "READY  http://$HOST:$PORT/v1   (profile $PROFILE)"
