#!/usr/bin/env python3
"""Phase J4: multi-GPU architecture. usage: phase_j4.py STAGE   STAGE in probe tensor asym order"""
import sys
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
import phase_j

C = "-ngl auto -fitt 64 -t 6 -b 2048 -ub 1024 --load-mode none -fa on -ctk q4_0 -ctv q4_0"
D3 = "--device CUDA0,CUDA1,CUDA2"
K = [32768, 131072]
st = sys.argv[1]
go = lambda n, a, ctxs, gpus="0,1,2", **kw: phase_j.run(n, a.split(), ctxs, gpus=gpus, phase="J4", csvname="gpu_scaling.csv", **kw)
if st == "probe":  # does -sm tensor / row work at all in this build without P2P?
    for sm in ("tensor", "row"):
        go(f"probe_sm_{sm}", f"{D3} --split-mode {sm} {C}", [16384], reps=1, tests=("needle",), alloc_only=False, wait=600)
elif st == "tensor":
    go("3gpu_tensor", f"{D3} --split-mode tensor {C}", K)
    go("2gpu_tensor_g01", f"--device CUDA0,CUDA1 --split-mode tensor {C}", [32768], gpus="0,1")
elif st == "asym":
    for ts in ("3,3,2", "2,2,1", "5,5,3"):
        go(f"3gpu_ts{ts.replace(',', '')}", f"{D3} --split-mode layer {C} -ts {ts}", K)
elif st == "order":  # x8 card first / last, auto split (CUDA_VISIBLE_DEVICES reorders physical devices)
    go("3gpu_order_201", f"{D3} --split-mode layer {C}", K, gpus="2,0,1")
    go("3gpu_order_021", f"{D3} --split-mode layer {C}", K, gpus="0,2,1")
