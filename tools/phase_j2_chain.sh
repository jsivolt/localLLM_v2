#!/usr/bin/env bash
cd /home/sihot/localLLM_v2
for s in triple pairs triple_split single single_profile; do
  python3 tools/gpumon.py j2_driver_$s -- python3 tools/phase_j2.py $s >> logs/phase_j2_$s.log 2>&1
  echo "stage $s rc=$?" >> logs/phase_j2_chain.log
done
echo DONE >> logs/phase_j2_chain.log
