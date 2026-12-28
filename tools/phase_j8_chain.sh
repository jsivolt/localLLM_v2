#!/bin/bash
cd /home/sihot/localLLM_v2
bash tools/phase_j8_restart.sh speed_3gpu 2 8092 > logs/j8_restart_speed.log 2>&1
bash tools/phase_j8_stress_run.sh speed_3gpu 6 16384 speed_3gpu > logs/j8_stress_speed.log 2>&1
bash tools/phase_j8_restart.sh long_context_3gpu 2 8092 > logs/j8_restart_long.log 2>&1
bash tools/phase_j8_stress_run.sh long_context_3gpu 10 131072 long_context_3gpu > logs/j8_stress_long.log 2>&1
echo DONE > logs/j8_chain.done
