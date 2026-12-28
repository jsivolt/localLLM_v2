#!/usr/bin/env bash
# Start the Inference Gateway (FastAPI/uvicorn) on loopback. Never touches the model server or production port 8090.
# Env: GW_HOST (127.0.0.1) GW_PORT (8088) GATEWAY_CONFIG (configs/gateway.yaml) GW_TAG (gateway)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
HOST=${GW_HOST:-127.0.0.1}; PORT=${GW_PORT:-8088}; TAG=${GW_TAG:-gateway}
export GATEWAY_CONFIG=${GATEWAY_CONFIG:-$ROOT/configs/gateway.yaml}
export PYTHONWARNINGS=ignore PYTHONPATH=$ROOT${PYTHONPATH:+:$PYTHONPATH}
mkdir -p run logs
[ "$PORT" = 8090 ] && { echo "refusing port 8090 (production)"; exit 2; }
if ss -ltn 2>/dev/null | awk '{print $4}' | grep -q ":$PORT\$"; then echo "port $PORT busy"; exit 3; fi
[ -f configs/gateway_clients.yaml ] || python3 tools/gen_gateway_keys.py
nohup python3 -m uvicorn inference_gateway.app:factory --factory --host "$HOST" --port "$PORT" --log-level warning --no-access-log > "logs/$TAG.log" 2>&1 &
echo $! > "run/$TAG.pid"
for i in $(seq 1 40); do
  if curl -fsS -m 2 "http://$HOST:$PORT/health" >/dev/null 2>&1; then echo "gateway up on $HOST:$PORT (pid $(cat run/$TAG.pid))"; exit 0; fi
  kill -0 "$(cat run/$TAG.pid)" 2>/dev/null || { echo "gateway exited; see logs/$TAG.log"; tail -20 "logs/$TAG.log"; exit 1; }
  sleep 0.5
done
echo "gateway not healthy in 20s (backend may be down; process still running pid $(cat run/$TAG.pid))"; exit 4
