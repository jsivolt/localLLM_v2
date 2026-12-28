#!/usr/bin/env bash
# Start the ONE shared Qwen4-35B-A3B llama-server (text + vision + video + tools) that the Inference Gateway sits in front of.
# Default: 127.0.0.1:8091, 3 GPU layer split, 128K f16 KV, MTP-2, -ub 512, mmproj F16 on the default device (Phase J/L validated).
# Never touches the production service on 8090 (separate pid file run/unified.pid, log logs/unified.log).
# env (all optional):
#   PORT=8091  HOST=127.0.0.1  GPUS=CUDA0,CUDA1,CUDA2  CTX=131072 (TOTAL KV tokens; with KVU=1 shared by all slots)  KV=f16|q8_0|q4_0
#   NP=1 (parallel slots)  KVU=auto|1|0 (auto: llama-server default; 1 = -kvu shared KV pool; 0 = -no-kvu, ctx split per slot)
#   LV=4 (llama-server log verbosity; 4 prints tensor/KV/compute buffer allocation + per-request timings; 0 = default)  FITT=64  UB=512  BATCH=2048  MTP_N=2 (0 = off)  CACHE_RAM=8192  THREADS=6  EXTRA="..."  CANARY=1  TAG=unified
# usage: scripts/start_unified_server.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="${TAG:-unified}"
PORT="${PORT:-8091}"; HOST="${HOST:-127.0.0.1}"
GPUS="${GPUS:-CUDA0,CUDA1,CUDA2}"; CTX="${CTX:-131072}"; KV="${KV:-f16}"
NP="${NP:-1}"; KVU="${KVU:-auto}"; FITT="${FITT:-64}"; UB="${UB:-512}"; BATCH="${BATCH:-2048}"; MTP_N="${MTP_N:-2}"
CACHE_RAM="${CACHE_RAM:-8192}"; THREADS="${THREADS:-6}"; LV="${LV:-4}"
MODEL="$ROOT/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
MMPROJ="$ROOT/models/mmproj/mmproj-F16.gguf"
BIN="$ROOT/llama.cpp/build/bin/llama-server"
KEYFILE="$ROOT/configs/api_key"
FFMPEG_DIR="${FFMPEG_DIR:-/home/sihot/.local/lib/python3.10/site-packages/static_ffmpeg/bin/linux}"
RUN="$ROOT/run"; mkdir -p "$RUN" "$ROOT/logs"
PIDFILE="$RUN/$TAG.pid"; LOG="$ROOT/logs/$TAG.log"
export LD_LIBRARY_PATH="$ROOT/tools/cuda-13.0/lib:$ROOT/llama.cpp/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[[ "$PORT" == "8090" ]] && { echo "refusing to use production port 8090" >&2; exit 1; }
if ss -ltn "( sport = :$PORT )" 2>/dev/null | grep -q LISTEN; then echo "port $PORT busy" >&2; exit 1; fi
# one-model-instance guard: refuse if any other llama-server already holds the model
if pgrep -f "llama-server .*Qwen4-35B-A3B" >/dev/null 2>&1; then
  echo "another llama-server with the Qwen4 model is already running (would load the model twice):" >&2
  pgrep -af "llama-server .*Qwen4-35B-A3B" | cut -c1-120 >&2; exit 1
fi
[[ -s "$KEYFILE" ]] || { echo "missing $KEYFILE" >&2; exit 1; }
[[ -s "$MMPROJ" ]] || { echo "missing $MMPROJ" >&2; exit 1; }

ARGS=(-m "$MODEL" --alias qwen4-35b-a3b --device "$GPUS" --split-mode layer -ngl auto -fitt "$FITT"
      -c "$CTX" -t "$THREADS" -b "$BATCH" -ub "$UB" --load-mode none -fa on -np "$NP" --cache-ram "$CACHE_RAM"
      --mmproj "$MMPROJ" --video-ffmpeg-dir "$FFMPEG_DIR" --metrics)
[[ "$LV" != "0" ]] && ARGS+=(-lv "$LV")
[[ "$KV" != "f16" ]] && ARGS+=(-ctk "$KV" -ctv "$KV")
[[ "$MTP_N" != "0" ]] && ARGS+=(--spec-type draft-mtp --spec-draft-n-max "$MTP_N")
case "$KVU" in 1) ARGS+=(-kvu) ;; 0) ARGS+=(-no-kvu) ;; esac
# shellcheck disable=SC2206
[[ -n "${EXTRA:-}" ]] && ARGS+=($EXTRA)

echo "Starting unified Qwen4 server '$TAG' on $HOST:$PORT (np=$NP kvu=$KVU ctx=$CTX mtp=$MTP_N ub=$UB) log $LOG"
setsid nohup "$BIN" "${ARGS[@]}" --host "$HOST" --port "$PORT" --api-key-file "$KEYFILE" --jinja --no-webui \
  >"$LOG" 2>&1 < /dev/null &
echo $! > "$PIDFILE"
for i in $(seq 1 300); do
  if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo "ERROR: server exited; see $LOG" >&2; tail -n 15 "$LOG" >&2; rm -f "$PIDFILE"; exit 1; fi
  if curl -fs -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "healthy after ~$((i*2)) s (pid $(cat "$PIDFILE"))"; break; fi
  sleep 2
  [[ $i -eq 300 ]] && { echo "ERROR: health timeout" >&2; exit 1; }
done
if [[ "${CANARY:-1}" == "1" ]]; then
  python3 "$ROOT/scripts/vision_canary.py" --port "$PORT" --key-file "$KEYFILE" || { echo "canary FAILED" >&2; exit 2; }
fi
echo "READY  http://$HOST:$PORT/v1  (tag $TAG, pid $(cat "$PIDFILE"))"
