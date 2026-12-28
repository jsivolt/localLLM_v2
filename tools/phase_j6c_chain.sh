#!/bin/bash
cd /home/sihot/localLLM_v2
for N in 0 3; do python3 tools/phase_j6c.py $N > logs/phase_j6c_n$N.log 2>&1; echo "N=$N rc=$?" >> logs/phase_j6c_chain.log; done
echo DONE >> logs/phase_j6c_chain.log
