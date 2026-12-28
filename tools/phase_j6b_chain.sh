#!/bin/bash
cd /home/sihot/localLLM_v2
for N in 0 2 3 4; do python3 tools/phase_j6b.py $N 512 > logs/phase_j6b_n$N.log 2>&1; echo "N=$N rc=$?" >> logs/phase_j6b_chain.log; done
echo DONE >> logs/phase_j6b_chain.log
