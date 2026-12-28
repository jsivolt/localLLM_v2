#!/usr/bin/env bash
# Phase J8: service restart validation for a Phase J profile (test port, loopback only; never touches port 8090).
# usage: tools/phase_j8_restart.sh PROFILE [CYCLES] [PORT]
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE="${1:?profile}"; CYCLES="${2:-3}"; PORT="${3:-8092}"
export CFG="$ROOT/configs/optimal_config.phase_j.json" PORT HOST=127.0.0.1
OUT="$ROOT/results/phase_j/restart.csv"
[[ -f "$OUT" ]] || echo "timestamp,profile,cycle,start_rc,startup_s,health,canary_rc,vram_mib_after_start,vram_mib_after_stop,stop_rc" > "$OUT"
KEY="$(cat "$ROOT/configs/api_key")"
fail=0
for c in $(seq 1 "$CYCLES"); do
  t0=$(date +%s)
  "$ROOT/scripts/start_inference.sh" "$PROFILE" > "$ROOT/logs/j8_restart_${PROFILE}_$c.log" 2>&1; src=$?
  t1=$(date +%s)
  health=$(curl -s -o /dev/null -w '%{http_code}' -m 5 "http://127.0.0.1:$PORT/health")
  unauth=$(curl -s -o /dev/null -w '%{http_code}' -m 5 "http://127.0.0.1:$PORT/v1/models")
  auth=$(curl -s -o /dev/null -w '%{http_code}' -m 5 -H "Authorization: Bearer $KEY" "http://127.0.0.1:$PORT/v1/models")
  python3 "$ROOT/scripts/canary.py" --port "$PORT" --key-file "$ROOT/configs/api_key" > "$ROOT/logs/j8_canary_${PROFILE}_$c.log" 2>&1; crc=$?
  vstart=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' '/' | sed 's#/$##')
  "$ROOT/scripts/stop_inference.sh" > /dev/null 2>&1; strc=$?
  sleep 3
  vstop=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' '/' | sed 's#/$##')
  echo "$(date '+%F %T'),$PROFILE,$c,$src,$((t1-t0)),health=$health;noauth=$unauth;auth=$auth,$crc,$vstart,$vstop,$strc" | tee -a "$OUT"
  [[ $src -ne 0 || $crc -ne 0 || $health != 200 || $unauth != 401 || $auth != 200 ]] && fail=1
done
echo "RESTART_RESULT profile=$PROFILE fail=$fail"
exit $fail
