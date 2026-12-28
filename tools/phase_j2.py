#!/usr/bin/env python3
"""Phase J2: GPU scaling matrix (1 / 2 / 3 x RTX 3060, layer split), identical model, corpus, needle protocol, Q4_0 KV, MTP off.
Common recipe = Phase I per-context long_context servers: -t 6 -b 2048 -ub 1024 -fa on -ctk q4_0 -ctv q4_0 -fitt 64 -ngl auto, -c == tested ctx.
usage: phase_j2.py STAGE   STAGE in single pairs triple triple_split single_profile"""
import sys
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
import phase_j

COMMON = "-ngl auto -fitt 64 -t 6 -b 2048 -ub 1024 --load-mode none -fa on -ctk q4_0 -ctv q4_0"
K = [16384, 32768, 65536, 131072]


def go(name, dev, split, gpus, ctxs, extra=""):
    phase_j.run(name, f"--device {dev} --split-mode {split} {COMMON} {extra}".split(), ctxs, gpus=gpus, phase="J2")


stage = sys.argv[1]
if stage == "single":
    for g in (0, 1, 2):  # every card at 16K/32K to confirm card-to-card consistency
        go(f"1gpu_g{g}", "CUDA0", "none", str(g), K[:2])
    go("1gpu_g0", "CUDA0", "none", "0", K[2:])  # 64K/128K single-GPU reference on GPU0
elif stage == "pairs":
    go("2gpu_g01", "CUDA0,CUDA1", "layer", "0,1", K)  # the existing production pair = baseline
    go("2gpu_g02", "CUDA0,CUDA1", "layer", "0,2", [32768, 131072])
    go("2gpu_g12", "CUDA0,CUDA1", "layer", "1,2", [32768, 131072])
elif stage == "triple":
    go("3gpu_auto", "CUDA0,CUDA1,CUDA2", "layer", "0,1,2", K)
elif stage == "triple_split":
    go("3gpu_balanced_ts111", "CUDA0,CUDA1,CUDA2", "layer", "0,1,2", [32768, 131072], "-ts 1,1,1")
    go("3gpu_custom_ts443", "CUDA0,CUDA1,CUDA2", "layer", "0,1,2", [32768, 131072], "-ts 4,4,3")
elif stage == "single_profile":
    # the Phase I tuned single_gpu recipe on each card (f16 KV, -t 16, -b/-ub 4096) at 32K
    for g in (0, 1, 2):
        phase_j.run(f"1gpu_profile_g{g}", f"--device CUDA0 --split-mode none -ngl auto -fitt 64 -t 16 -b 4096 -ub 4096 --load-mode none -fa on".split(),
                    [32768], gpus=str(g), phase="J2")
