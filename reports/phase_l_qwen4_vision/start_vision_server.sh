#!/usr/bin/env bash
# Start the Qwen4-35B-A3B VISION test/serving instance (llama-server + mmproj) on port 8091.
# Never touches the production service on 8090 (separate pid file, separate log).
# env (all optional):
#   PORT=8091  HOST=127.0.0.1 (default; 0.0.0.0 = LAN, API key still required)  GPUS=CUDA0,CUDA1,CUDA2  CTX=32768  KV=f16|q8_0|q4_0
#   FITT=64 (per-device free-VRAM target in MiB; 1 GPU: 64 OOMed with a 1080p image, 1024 worked; 2 GPUs: 1024 was used in L5, 64 not tested)
#   UB=2048  MTP_N=0 (0 = MTP off)  MMDEV=<device|none> (default: follows --device)  CACHE_RAM=4096
#   EXTRA="..."  extra llama-server args (e.g. "--image-max-tokens 1024"; --video-fps had no effect in L4)
#   NO_MMPROJ=1  start text-only (for the L5 "vision weights absent" baseline)  CANARY=0
# usage: scripts/start_vision_server.sh [tag]     (tag only names the log/pid files)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="${1:-default}"
PORT="${PORT:-8091}"; HOST="${HOST:-127.0.0.1}"
GPUS="${GPUS:-CUDA0,CUDA1,CUDA2}"; CTX="${CTX:-32768}"; KV="${KV:-f16}"
FITT="${FITT:-64}"; UB="${UB:-2048}"; MTP_N="${MTP_N:-0}"; CACHE_RAM="${CACHE_RAM:-4096}"
MODEL="$ROOT/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
MMPROJ="$ROOT/models/mmproj/mmproj-F16.gguf"
BIN="$ROOT/llama.cpp/build/bin/llama-server"
KEYFILE="$ROOT/configs/api_key"
RUN="$ROOT/run"; mkdir -p "$RUN" "$ROOT/logs"
PIDFILE="$RUN/vision-$TAG.pid"; LOG="$ROOT/logs/vision_${TAG}.log"
export LD_LIBRARY_PATH="$ROOT/tools/cuda-13.0/lib:$ROOT/llama.cpp/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[[ "$PORT" == "8090" ]] && { echo "refusing to use production port 8090" >&2; exit 1; }
if ss -ltn "( sport = :$PORT )" 2>/dev/null | grep -q LISTEN; then echo "port $PORT busy" >&2; exit 1; fi
[[ -s "$KEYFILE" ]] || { echo "missing $KEYFILE (created by scripts/start_inference.sh)" >&2; exit 1; }
[[ -s "$MMPROJ" ]] || { echo "missing $MMPROJ" >&2; exit 1; }

ARGS=(-m "$MODEL" --alias qwen4-35b-a3b --device "$GPUS" --split-mode layer -ngl auto -fitt "$FITT"
      -c "$CTX" -t 6 -b 2048 -ub "$UB" --load-mode none -fa on -np 1 --cache-ram "$CACHE_RAM")
[[ "$KV" != "f16" ]] && ARGS+=(-ctk "$KV" -ctv "$KV")
[[ "$MTP_N" != "0" ]] && ARGS+=(--spec-type draft-mtp --spec-draft-n-max "$MTP_N")
if [[ "${NO_MMPROJ:-0}" != "1" ]]; then
  ARGS+=(--mmproj "$MMPROJ")
  [[ -n "${MMDEV:-}" ]] && ARGS+=(-mmdev "$MMDEV")
fi
# shellcheck disable=SC2206
[[ -n "${EXTRA:-}" ]] && ARGS+=($EXTRA)

echo "Starting vision instance '$TAG' on $HOST:$PORT (log $LOG)"
setsid nohup "$BIN" "${ARGS[@]}" --host "$HOST" --port "$PORT" --api-key-file "$KEYFILE" --jinja --no-webui \
  >"$LOG" 2>&1 < /dev/null &
echo $! > "$PIDFILE"
for i in $(seq 1 300); do
  if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo "ERROR: server exited; see $LOG" >&2; tail -n 15 "$LOG" >&2; rm -f "$PIDFILE"; exit 1; fi
  if curl -fs -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "healthy after ~$((i*2)) s (pid $(cat "$PIDFILE"))"; break; fi
  sleep 2
  [[ $i -eq 300 ]] && { echo "ERROR: health timeout" >&2; exit 1; }
done
if [[ "${CANARY:-1}" == "1" && "${NO_MMPROJ:-0}" != "1" ]]; then
  python3 "$ROOT/scripts/vision_canary.py" --port "$PORT" --key-file "$KEYFILE" || { echo "vision canary FAILED" >&2; exit 2; }
fi
echo "READY  http://$HOST:$PORT/v1  (tag $TAG, pid $(cat "$PIDFILE"))"
