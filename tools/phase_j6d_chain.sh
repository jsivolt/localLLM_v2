#!/bin/bash
cd /home/sihot/localLLM_v2
python3 tools/phase_j6d.py 0 512 f16 12 > logs/phase_j6d_a.log 2>&1
python3 tools/phase_j6d.py 0 2048 f16 12 > logs/phase_j6d_b.log 2>&1
python3 tools/phase_j6d.py 0 2048 q4_0 12 > logs/phase_j6d_c.log 2>&1
python3 tools/phase_j6d.py 2 512 f16 12 > logs/phase_j6d_d.log 2>&1
python3 tools/phase_j6d.py 0 512 q4_0 12 > logs/phase_j6d_e.log 2>&1
echo DONE > logs/phase_j6d.done
