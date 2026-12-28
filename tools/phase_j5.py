#!/usr/bin/env python3
"""Phase J5: CPU threads / batch / micro-batch on 3 GPUs (layer split, auto, Q4_0 KV). Staged, not a Cartesian product.
usage: phase_j5.py STAGE   STAGE in threads ub128k batch mtp_ub mtp_thr"""
import sys
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
import phase_j

D3 = "--device CUDA0,CUDA1,CUDA2 --split-mode layer -ngl auto -fitt 64 --load-mode none -fa on -ctk q4_0 -ctv q4_0"
MTP = "--spec-type draft-mtp --spec-draft-n-max 3"
go = lambda n, a, ctxs, **kw: phase_j.run(n, a.split(), ctxs, gpus="0,1,2", phase="J5", csvname="gpu_scaling.csv", **kw)
st = sys.argv[1]
if st == "threads":  # stage 1: threads at 32K, b2048/ub1024 (experts are all on GPU: threads should matter little)
    for t in (4, 6, 8, 10, 16, 20):
        go(f"thr{t}", f"{D3} -t {t} -b 2048 -ub 1024", [32768])
elif st == "ub":  # stage 2: micro-batch at 32K
    for b, ub in ((2048, 512), (2048, 1024), (2048, 2048), (4096, 4096), (8192, 8192)):
        go(f"b{b}_ub{ub}", f"{D3} -t 6 -b {b} -ub {ub}", [32768])
elif st == "ub128k":  # stage 3: micro-batch at 128K (VRAM headroom matters here)
    for b, ub in ((2048, 512), (2048, 1024), (2048, 2048), (4096, 4096), (8192, 8192)):
        go(f"b{b}_ub{ub}", f"{D3} -t 6 -b {b} -ub {ub}", [131072])
elif st == "batch":  # stage 4: logical batch at fixed ub
    for b in (4096, 8192):
        go(f"b{b}_ub2048", f"{D3} -t 6 -b {b} -ub 2048", [32768])
elif st == "mtp_ub":  # MTP-3 micro-batch at 128K (agent profile used 512)
    for ub in (512, 1024, 2048):
        go(f"mtp3_ub{ub}", f"{D3} -t 6 -b 2048 -ub {ub} {MTP}", [131072], tests=("needle", "tg"))
elif st == "mtp_thr":  # threads with MTP-3 at 32K
    for t in (4, 6, 10, 20):
        go(f"mtp3_thr{t}", f"{D3} -t {t} -b 2048 -ub 1024 {MTP}", [32768])
