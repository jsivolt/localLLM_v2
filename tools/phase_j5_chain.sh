#!/usr/bin/env bash
cd /home/sihot/localLLM_v2
for s in threads ub batch ub128k mtp_ub mtp_thr; do
  python3 tools/gpumon.py j5_driver_$s -- python3 tools/phase_j5.py $s >> logs/phase_j5_$s.log 2>&1
  echo "stage $s rc=$?" >> logs/phase_j5_chain.log
done
echo DONE >> logs/phase_j5_chain.log
