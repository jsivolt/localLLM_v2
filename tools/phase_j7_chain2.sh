#!/bin/bash
cd /home/sihot/localLLM_v2
until grep -q DONE logs/phase_j7_chain1.log 2>/dev/null; do sleep 20; done
python3 tools/phase_j7.py kv 131072 2 > logs/phase_j7_kv_mtp2.log 2>&1; echo "j7 kv mtp2 rc=$?" >> logs/phase_j7_chain2.log
python3 tools/phase_j7.py ext q4_0 > logs/phase_j7_ext_q4.log 2>&1; echo "j7 ext q4_0 rc=$?" >> logs/phase_j7_chain2.log
python3 tools/phase_j7.py ext q8_0 > logs/phase_j7_ext_q8.log 2>&1; echo "j7 ext q8_0 rc=$?" >> logs/phase_j7_chain2.log
echo DONE >> logs/phase_j7_chain2.log
