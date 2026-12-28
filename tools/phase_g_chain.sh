#!/bin/bash
cd /home/sihot/localLLM_v2
P="python3 tools/phase_g.py final"
$P 128K q4_0 3
$P 128K q8_0 3
$P 64K q4_0 3
$P 32K f16 3
$P 16K f16 3
$P 128K q4_0 3 --mtp
$P 128K q8_0 3 --mtp
echo CHAIN_DONE
