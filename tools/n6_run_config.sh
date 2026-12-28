#!/usr/bin/env bash
# usage: n6_run_config.sh <label> <NP> <KVU> <MTP_N> [bench|capacity]
# Restarts the unified server (test instance on 8091) + gateway with the given slot configuration and runs the N6 benchmark. Never touches port 8090.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
LABEL="$1"; NPS="$2"; KVU="$3"; MTP="$4"; MODE="${5:-bench}"
export PYTHONWARNINGS=ignore
scripts/stop_gateway.sh >/dev/null 2>&1 || true
scripts/stop_unified_server.sh >/dev/null 2>&1 || true
sleep 3
if ! NP="$NPS" KVU="$KVU" MTP_N="$MTP" scripts/start_unified_server.sh > "logs/n6_start_$LABEL.log" 2>&1; then
  echo "START FAILED for $LABEL"; tail -5 "logs/n6_start_$LABEL.log"; cp logs/unified.log "logs/n6_unified_$LABEL.failed.log" 2>/dev/null; exit 2
fi
cp logs/unified.log "logs/n6_unified_$LABEL.startup.log"
scripts/start_gateway.sh
python3 - <<P
import json, requests, sys
sys.path.insert(0, "tools")
from n_common import read_key
h = {"Authorization": "Bearer " + read_key()}
p = requests.get("http://127.0.0.1:8091/props", headers=h).json(); s = requests.get("http://127.0.0.1:8091/slots", headers=h).json()
d = {"label": "$LABEL", "total_slots": p.get("total_slots"), "n_ctx_per_slot": [x.get("n_ctx") for x in s], "modalities": p.get("modalities")}
print(d); json.dump(d, open("results/phase_n/n6_capacity_$LABEL.json", "w"))
P
nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' '; echo
ONLY_ARG=(); [[ -n "${N6_ONLY:-}" ]] && ONLY_ARG=(--only "$N6_ONLY")
if [[ "$MODE" == "bench" ]]; then python3 tools/n6_concurrency.py --config "$LABEL" "${ONLY_ARG[@]}" > "logs/n6_$LABEL.log" 2>&1; tail -2 "logs/n6_$LABEL.log"; fi
