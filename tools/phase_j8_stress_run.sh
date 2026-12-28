#!/bin/bash
# usage: phase_j8_stress_run.sh PROFILE MINUTES CTX LABEL   (test port 8092, loopback only)
cd /home/sihot/localLLM_v2
export CFG=configs/optimal_config.phase_j.json PORT=8092 HOST=127.0.0.1
scripts/start_inference.sh "$1" || exit 1
python3 tools/phase_j8_stress.py 8092 "$2" "$4" "$3"; rc=$?
scripts/stop_inference.sh
echo "STRESS_RC=$rc"
exit $rc
