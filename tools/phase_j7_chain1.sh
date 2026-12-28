#!/bin/bash
cd /home/sihot/localLLM_v2
for N in 1 2; do python3 tools/phase_j6b.py $N 512 131072 6 > logs/phase_j6b_n${N}b.log 2>&1; echo "j6b N=$N rc=$?" >> logs/phase_j7_chain1.log; done
python3 tools/phase_j7.py kv > logs/phase_j7_kv.log 2>&1; echo "j7 kv rc=$?" >> logs/phase_j7_chain1.log
python3 tools/phase_j7.py ppl > logs/phase_j7_ppl.log 2>&1; echo "j7 ppl rc=$?" >> logs/phase_j7_chain1.log
echo DONE >> logs/phase_j7_chain1.log
