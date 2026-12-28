#!/usr/bin/env bash
# Health check for the llama.cpp service.  usage: scripts/health_check.sh [--canary]
# Exit 0 = healthy.  --canary additionally runs the correctness canary (needs the API key file).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${PORT:-8090}"
KEYFILE="$ROOT/configs/api_key"
PIDFILE="$ROOT/run/llama-server.pid"

rc=0
if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "process : running (pid $(cat "$PIDFILE"), profile $(cat "$ROOT/run/profile" 2>/dev/null || echo '?'))"
else
  echo "process : NOT running"; rc=1
fi

code=$(curl -s -o /dev/null -m 5 -w '%{http_code}' "http://127.0.0.1:$PORT/health" || true)
echo "/health : HTTP ${code:-000}"
[[ "$code" == "200" ]] || rc=1

if [[ -s "$KEYFILE" ]]; then
  KEY="$(cat "$KEYFILE")"
  m=$(curl -s -m 5 -H "Authorization: Bearer $KEY" "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import sys,json;print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || true)
  echo "model   : ${m:-<unreachable>}"
  [[ -n "$m" ]] || rc=1
  echo "GPU mem : $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | tr '\n' ';')"
fi

if [[ "${1:-}" == "--canary" && $rc -eq 0 ]]; then
  python3 "$ROOT/scripts/canary.py" --port "$PORT" --key-file "$KEYFILE" || rc=1
fi
[[ $rc -eq 0 ]] && echo "RESULT  : HEALTHY" || echo "RESULT  : UNHEALTHY"
exit $rc
