#!/usr/bin/env python3
"""Phase J3 (part b): where does --fit start moving weights off the GPUs (threshold), and real peak VRAM with a >=90 % full 128K window."""
import sys
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
import phase_j
B = "--device CUDA0,CUDA1,CUDA2 --split-mode layer -t 6 -b 2048 -fa on --load-mode none -ngl auto"
MTP = "--spec-type draft-mtp --spec-draft-n-max 3"
for t in (3072, 3584, 4096):  # f16 KV + MTP at 128K: free after load is ~1.7-3.4 GiB per GPU
    phase_j.run(f"3g_mtp3_f16_fitt{t}", f"{B} -fitt {t} -ub 512 {MTP}".split(), [131072], gpus="0,1,2", phase="J3", csvname="j3_residency.csv", reps=1, tests=("tg",))
# real peak VRAM: full 128K window (needle rep 1 @50%), MTP on/off, q4/f16
for nm, kv, ub, mtp in (("q4_mtp3", "-ctk q4_0 -ctv q4_0", 512, MTP), ("f16_mtp3", "", 512, MTP), ("f16_off", "", 1024, ""), ("q8_mtp3", "-ctk q8_0 -ctv q8_0", 512, MTP)):
    phase_j.run(f"3g_fullwin_{nm}", f"{B} -fitt 64 -ub {ub} {kv} {mtp}".split(), [131072], gpus="0,1,2", phase="J3", csvname="j3_residency.csv", reps=1, tests=("needle", "tg"), pos=(0.5,))
