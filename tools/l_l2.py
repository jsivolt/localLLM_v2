#!/usr/bin/env python3
"""Phase L2: VRAM cost of the vision encoder (text-only vs +mmproj, 3 GPU, 32K, f16 KV, MTP off) and peak after images of each size."""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l_lib import VServer, ROOT
from l_tasks import P
res = {}
for name, mm in (("text_only", False), ("with_mmproj", True)):
    with VServer("l2_" + name, mmproj=mm) as s:
        idle = s.gpu_idle_mib()
        log = open(s.log_path).read()
        buf = re.findall(r"(CUDA\d|CUDA_Host|CPU_Mapped)\s+(?:model|KV|compute|RS) buffer size =\s+([\d.]+) MiB", log)
        mt = re.findall(r"mtmd_context:\s+(\S+) compute buffer size =\s+([\d.]+)", log)
        mm_model = re.findall(r"model size:\s+([\d.]+) MiB", log)
        peaks = {}
        if mm:
            for W in (640, 1280, 1920, 3840):
                t0 = __import__("time").time()
                r, m = s.ask("Describe this image.", [P("ocr_invoice", W)], max_tokens=32)
                peaks[W] = s.sampler.summary(t0)["vram"]
        res[name] = {"idle_mib": idle, "load_s": round(s.load_s, 1), "mtmd_compute": mt, "mmproj_weights_mib": mm_model, "peak_after_img_mib": peaks,
                     "log_buffers": [(a, float(b)) for a, b in buf][:40]}
        print(name, json.dumps({k: v for k, v in res[name].items() if k != "log_buffers"}), flush=True)
json.dump(res, open(f"{ROOT}/results/phase_l/l2_vram.json", "w"), indent=1)
