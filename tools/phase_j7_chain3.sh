#!/bin/bash
cd /home/sihot/localLLM_v2
until grep -q DONE logs/phase_j7_chain2.log 2>/dev/null; do sleep 20; done
J7_UB=2048 python3 tools/phase_j7.py kv 131072 0 f16 > logs/phase_j7_kv_f16_ub2048.log 2>&1; echo "kv f16 ub2048 rc=$?" >> logs/phase_j7_chain3.log
python3 tools/phase_j7_session.py 128K f16 2048 0 > logs/phase_j7_session_f16_off.log 2>&1; echo "session f16 off rc=$?" >> logs/phase_j7_chain3.log
python3 tools/phase_j7_session.py 128K f16 512 2 > logs/phase_j7_session_f16_mtp2.log 2>&1; echo "session f16 mtp2 rc=$?" >> logs/phase_j7_chain3.log
echo DONE >> logs/phase_j7_chain3.log
