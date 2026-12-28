#!/usr/bin/env bash
cd /home/sihot/localLLM_v2
for s in tensor asym order; do
  python3 tools/gpumon.py j4_driver_$s -- python3 tools/phase_j4.py $s >> logs/phase_j4_$s.log 2>&1
  echo "stage $s rc=$?" >> logs/phase_j4_chain.log
done
echo DONE >> logs/phase_j4_chain.log
