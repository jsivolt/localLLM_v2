#!/usr/bin/env bash
cd /home/sihot/localLLM_v2
for n in 0 1 2 3 4 5 6; do
  python3 tools/gpumon.py j6_driver_n$n -- python3 tools/phase_j6.py $n 512 >> logs/phase_j6_n$n.log 2>&1
  echo "N=$n rc=$?" >> logs/phase_j6_chain.log
done
python3 tools/gpumon.py j6_driver_n0_ub2048 -- python3 tools/phase_j6.py 0 2048 >> logs/phase_j6_n0_ub2048.log 2>&1
echo "N=0 ub2048 rc=$?" >> logs/phase_j6_chain.log
echo DONE >> logs/phase_j6_chain.log
