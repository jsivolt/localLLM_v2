#!/usr/bin/env python3
"""Phase J3: full-GPU weight residency. Each case starts the server, parses the allocation log (tensor_allocation.csv)
and runs a 1-rep correctness-gated short generation (j3_residency.csv). Perf is NOT the goal here.
usage: phase_j3.py"""
import sys
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
import phase_j

B = "--split-mode layer -t 6 -b 2048 -fa on --load-mode none"
D3 = "--device CUDA0,CUDA1,CUDA2"
D2 = "--device CUDA0,CUDA1"
MTP = "--spec-type draft-mtp --spec-draft-n-max 3"
Q4 = "-ctk q4_0 -ctv q4_0"
Q8 = "-ctk q8_0 -ctv q8_0"


def case(name, dev, gpus, ctx, flags):
    phase_j.run(name, f"{dev} {B} {flags}".split(), [ctx], gpus=gpus, phase="J3", csvname="j3_residency.csv", reps=1, tests=("tg",))


K128 = 131072
# ngl handling
case("3g_ngl_all_fitoff_q4", D3, "0,1,2", K128, f"-ngl all -fit off -ub 1024 {Q4}")
case("3g_ngl_all_fitoff_f16", D3, "0,1,2", K128, "-ngl all -fit off -ub 1024")
# fit targets (auto layer allocation), q4 and f16 KV at 128K
for t in (64, 128, 256, 512, 1024):
    case(f"3g_auto_fitt{t}_q4", D3, "0,1,2", K128, f"-ngl auto -fitt {t} -ub 1024 {Q4}")
for t in (64, 256, 1024, 2048):
    case(f"3g_auto_fitt{t}_f16", D3, "0,1,2", K128, f"-ngl auto -fitt {t} -ub 1024")
case("3g_auto_fitoff_q4", D3, "0,1,2", K128, f"-ngl auto -fit off -ub 1024 {Q4}")
# MTP residency
case("3g_mtp3_fitt64_q4_ub512", D3, "0,1,2", K128, f"-ngl auto -fitt 64 -ub 512 {Q4} {MTP}")
case("3g_mtp3_fitt64_q8_ub512", D3, "0,1,2", K128, f"-ngl auto -fitt 64 -ub 512 {Q8} {MTP}")
case("3g_mtp3_fitt64_f16_ub512", D3, "0,1,2", K128, f"-ngl auto -fitt 64 -ub 512 {MTP}")
case("3g_mtp3_fitt64_q4_16k_ub1024", D3, "0,1,2", 16384, f"-ngl auto -fitt 64 -ub 1024 {Q4} {MTP}")
# 2-GPU reference for the host-offload question at 128K
case("2g_ngl_all_fitoff_q4", D2, "0,1", K128, f"-ngl all -fit off -ub 1024 {Q4}")
case("2g_auto_fitt64_q4_mtp3", D2, "0,1", K128, f"-ngl auto -fitt 64 -ub 512 {Q4} {MTP}")
# larger context upper bound (alloc + sanity only)
case("3g_auto_fitt64_q4_192k", D3, "0,1,2", 196608, f"-ngl auto -fitt 64 -ub 1024 {Q4}")
case("3g_auto_fitt64_q4_256k", D3, "0,1,2", 262144, f"-ngl auto -fitt 64 -ub 1024 {Q4}")
