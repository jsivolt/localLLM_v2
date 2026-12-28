"""Parse llama-server startup log -> buffer allocation (MiB) and CPU-offload ratio of the main model."""
import re


def parse_alloc(path):
    d = {"model": {}, "kv": {}, "compute": {}, "mtmd": {}, "offloaded": None, "fit_target": {}}
    for l in open(path, errors="replace"):
        m = re.search(r"load_tensors:\s+(\S+) model buffer size =\s+([\d.]+) MiB", l)
        if m:
            d["model"][m.group(1)] = d["model"].get(m.group(1), 0) + float(m.group(2))
        m = re.search(r"llama_kv_cache:\s+(\S+) KV buffer size =\s+([\d.]+) MiB", l)
        if m:
            d["kv"][m.group(1)] = d["kv"].get(m.group(1), 0) + float(m.group(2))
        m = re.search(r"sched_reserve:\s+(\S+) compute buffer size =\s+([\d.]+) MiB", l)
        if m:
            d["compute"][m.group(1)] = float(m.group(2))
        m = re.search(r"mtmd_context:\s+(\S+) compute buffer size =\s+([\d.]+) MiB", l)
        if m:
            d["mtmd"][m.group(1)] = float(m.group(2))
        m = re.search(r"load_tensors: offloaded (\d+)/(\d+) layers", l)
        if m:
            d["offloaded"] = f"{m.group(1)}/{m.group(2)}"
        m = re.search(r"(CUDA\d) \(.*?\):\s+\d+ total,\s+\d+ used,\s+-?\d+ free vs\. target of\s+(\d+)", l)
        if m:
            d["fit_target"][m.group(1)] = int(m.group(2))
        m = re.search(r"clip_model_loader: model size:\s+([\d.]+) MiB", l)
        if m:
            d["mmproj_mib"] = float(m.group(1))
    gpu = sum(v for k, v in d["model"].items() if k.startswith("CUDA") and k != "CUDA_Host")
    d["gpu_model_mib"] = gpu
    d["host_model_mib"] = d["model"].get("CUDA_Host", 0)
    d["cpu_mapped_mib"] = d["model"].get("CPU_Mapped", 0) + d["model"].get("CPU", 0)
    return d
