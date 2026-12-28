#!/usr/bin/env python3
"""N4 live: sample the Gateway GPU monitor (/api/gpu, NVML) during real prefill + generation, cross-check against nvidia-smi."""
import glob, json, subprocess, threading, time, requests
from n_common import *

GW = "http://127.0.0.1:8088"
H = {"Authorization": "Bearer " + gw_key("admin")}
samples, stop = [], threading.Event()


def sampler():
    while not stop.is_set():
        try:
            g = requests.get(GW + "/api/gpu", headers=H, timeout=3).json()["gpus"]
            st = requests.get(GW + "/api/status", headers=H, timeout=3).json()["resources"]
            samples.append({"t": time.time(), "gpus": g, "conditions": [c["condition"] for c in st["conditions"]]})
        except Exception as e:
            samples.append({"t": time.time(), "err": str(e)[:80]})
        time.sleep(0.5)


txt = ""
for f in sorted(glob.glob(f"{ROOT}/reports/**/*.md", recursive=True)):
    txt += open(f, errors="ignore").read() + "\n"
    if len(txt) > 70000: break
phases = {}
th = threading.Thread(target=sampler); th.start(); time.sleep(2)
idle = samples[-1]
t0 = time.time()
r = chat(GW + "/v1", gw_key("opencode"), [{"role": "system", "content": f"[{time.time()}] " + txt[:70000]}, {"role": "user", "content": "Write 250 words about GPUs."}],
         stream=True, max_tokens=300, headers={"X-Session-Id": "n4live"})
t1 = time.time()
smi = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,power.draw,temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout
time.sleep(2); stop.set(); th.join()
ttft = r["ttft_s"]; tpre = t0 + ttft
out = {"request": {"ok": r["ok"], "ttft_s": ttft, "e2e_s": r["e2e_s"], "prompt_n": r["timings"].get("prompt_n"), "tg_tps": r["timings"].get("predicted_per_second")}, "per_gpu": {}}
for i in range(3):
    def col(k, lo, hi): return [s["gpus"][i][k] for s in samples if "gpus" in s and lo <= s["t"] <= hi and s["gpus"][i].get(k) is not None]
    row = {}
    for name, lo, hi in (("idle", 0, t0), ("prefill", t0, tpre), ("decode", tpre, t1)):
        u, p = col("util_gpu_pct", lo, hi), col("power_w", lo, hi)
        row[name] = {"n": len(u), "util_avg": round(sum(u) / len(u), 1) if u else None, "util_max": max(u) if u else None, "power_avg_w": round(sum(p) / len(p), 1) if p else None, "power_max_w": max(p) if p else None,
                     "temp_max_c": max(col("temp_c", lo, hi) or [None]), "sm_clock_max": max(col("sm_clock_mhz", lo, hi) or [None]),
                     "pcie_rx_max_MBs": round(max(col("pcie_rx_kbps", lo, hi) or [0]) / 1024, 1), "pcie_tx_max_MBs": round(max(col("pcie_tx_kbps", lo, hi) or [0]) / 1024, 1),
                     "vram_used_max_mib": max(col("mem_used_mib", lo, hi) or [None]), "vram_free_min_mib": min(col("mem_free_mib", lo, hi) or [None])}
    row["pcie_link_under_load"] = f"gen{max(col('pcie_gen', t0, t1) or [0])} x{max(col('pcie_width', t0, t1) or [0])}"
    out["per_gpu"][f"GPU{i}"] = row
out["conditions_seen"] = sorted({c for s in samples for c in s.get("conditions", [])})
out["nvidia_smi_during_load"] = smi.strip().splitlines()
out["sampler_errors"] = sum(1 for s in samples if "err" in s)
out["xid"] = requests.get(GW + "/api/gpu", headers=H).json().get("xid")
json.dump(out, open(f"{ROOT}/results/phase_n/n4_gpu_live.json", "w"), indent=1)
print(json.dumps(out, indent=1))
