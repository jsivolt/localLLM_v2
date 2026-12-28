#!/usr/bin/env python3
"""Phase J harness: N-GPU generalisation of tools/bench.py (same corpus, needle protocol, correctness gate).
Every row is correctness-gated (needle + arithmetic sequence); valid=0 rows are not results.
Writes results/phase_j/<csv> (historical results are never touched) and results/phase_j/tensor_allocation.csv
(parsed from the server's -lv 4 allocation log: per-device model / KV / RS / compute buffers, CPU/Host buffers).

usage: phase_j.py NAME CTXLIST 'server args' [--gpus 0,1,2] [--reps 3] [--phase J2] [--csv gpu_scaling.csv]
                  [--tests needle,tg] [--needle-pos 0.1,0.5,0.9] [--fill 0.9] [--alloc-only]
  --gpus  physical GPU indices made visible (CUDA_VISIBLE_DEVICES); the server then sees them as CUDA0..N-1.
  rep r (1-based) uses needle position needle-pos[(r-1) % len]; with the default 3 reps every position is hit once."""
import csv, os, re, subprocess, sys, time, threading
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
import bench
from bench import *

RES = f"{ROOT}/results/phase_j"
os.makedirs(RES, exist_ok=True)
NG = 3
FIELDS = ["timestamp", "phase", "config", "gpus", "run", "test", "ctx", "prompt_tokens", "gen_tokens", "pp_tps", "tg_tps",
          "ttft_s", "e2e_s", "draft_n", "draft_acc", "vram0_mib", "vram1_mib", "vram2_mib", "util0", "util1", "util2",
          "pwr0_w", "pwr1_w", "pwr2_w", "pwr_total_avg_w", "pwr_total_max_w", "temp_max_c", "rss_gib", "cpu_util",
          "pcie_rx0_mbs", "pcie_rx1_mbs", "pcie_rx2_mbs", "pcie_tx0_mbs", "pcie_tx1_mbs", "pcie_tx2_mbs",
          "correct", "valid", "notes", "args"]


class JSampler(bench.Sampler):
    """bench.Sampler plus power/temperature for every GPU (physical indices)."""
    def run(self):
        t0, i0 = self._cpu()
        while not self.stop_ev.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu,power.draw,temperature.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
                g = {}
                for l in out:
                    f = [x.strip() for x in l.split(",")]
                    g[int(f[0])] = (int(f[1]), int(f[2]), float(f[3]), int(f[4]))
                t1, i1 = self._cpu()
                cpu = 100.0 * (1 - (i1 - i0) / max(1, t1 - t0)); t0, i0 = t1, i1
                rss = 0.0
                try:
                    for l in open(f"/proc/{self.pid}/status"):
                        if l.startswith("VmRSS"):
                            rss = int(l.split()[1]) / 1048576
                except Exception:
                    pass
                self.window.append((time.time(), {"g": g, "cpu": cpu, "rss": rss, "pcie": dict(self.pcie)}))
            except Exception:
                pass
            time.sleep(0.4)

    def jsummary(self, t_from):
        w = [d for t, d in self.window if t >= t_from]
        if not w:
            return {}
        s = {"cpu": sum(d["cpu"] for d in w) / len(w), "rss": max(d["rss"] for d in w)}
        tots = []
        for d in w:
            tots.append(sum(v[2] for v in d["g"].values()))
        s["ptot_avg"], s["ptot_max"] = sum(tots) / len(tots), max(tots)
        s["tmax"] = max(v[3] for d in w for v in d["g"].values())
        for i in range(NG):
            s[f"vram{i}"] = max(d["g"].get(i, (0,))[0] for d in w)
            s[f"util{i}"] = sum(d["g"].get(i, (0, 0))[1] for d in w) / len(w)
            s[f"pwr{i}"] = sum(d["g"].get(i, (0, 0, 0))[2] for d in w) / len(w)
            s[f"rx{i}"] = max(d["pcie"].get(i, (0, 0))[0] for d in w)
            s[f"tx{i}"] = max(d["pcie"].get(i, (0, 0))[1] for d in w)
        return s


bench.Sampler = JSampler
DEFAULT_CSV = "gpu_scaling.csv"


def log_j(srv, phase, config, gpus, run, test, ctx, res, csvname, notes=""):
    r, tm = res["r"], res["r"]["timings"]
    s = srv.sampler.jsummary(res["t_from"])
    correct = res["found"] and res["seq_ok"]
    row = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "phase": phase, "config": config, "gpus": gpus, "run": run, "test": test,
           "ctx": ctx, "prompt_tokens": res["prompt_tokens"], "gen_tokens": tm.get("predicted_n", ""),
           "pp_tps": round(tm.get("prompt_per_second", 0), 1), "tg_tps": round(tm.get("predicted_per_second", 0), 2),
           "ttft_s": round(r["ttft"] or 0, 3), "e2e_s": round(r["e2e"], 3), "draft_n": tm.get("draft_n", ""),
           "draft_acc": tm.get("draft_n_accepted", ""),
           "pwr_total_avg_w": round(s.get("ptot_avg", 0), 1), "pwr_total_max_w": round(s.get("ptot_max", 0), 1),
           "temp_max_c": s.get("tmax", ""), "rss_gib": round(s.get("rss", 0), 2), "cpu_util": round(s.get("cpu", 0), 1),
           "correct": int(correct), "valid": int(correct),
           "notes": notes + ("" if correct else f" FAILED(found={res['found']},seq={res['seq_ok']}) out={res['text'][:80]!r}"),
           "args": " ".join(srv.args)}
    for i in range(NG):
        row[f"vram{i}_mib"] = s.get(f"vram{i}", "")
        row[f"util{i}"] = round(s.get(f"util{i}", 0), 1)
        row[f"pwr{i}_w"] = round(s.get(f"pwr{i}", 0), 1)
        row[f"pcie_rx{i}_mbs"] = s.get(f"rx{i}", "")
        row[f"pcie_tx{i}_mbs"] = s.get(f"tx{i}", "")
    path = f"{RES}/{csvname}"
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def fmtj(row):
    return (f"{row['config']} {row['test']} ctx={row['ctx']} pt={row['prompt_tokens']} PP={row['pp_tps']} TG={row['tg_tps']} "
            f"TTFT={row['ttft_s']} e2e={row['e2e_s']} vram=({row['vram0_mib']},{row['vram1_mib']},{row['vram2_mib']}) "
            f"P={row['pwr_total_avg_w']}W T={row['temp_max_c']} rss={row['rss_gib']} cpu={row['cpu_util']} ok={row['correct']}"
            + (f" draft={row['draft_acc']}/{row['draft_n']}" if row["draft_n"] != "" else ""))


# ------------------------------------------------------------------ allocation log parsing
ALLOC_FIELDS = ["timestamp", "phase", "config", "gpus", "ctx", "offloaded_layers", "cuda0_model_mib", "cuda1_model_mib", "cuda2_model_mib",
                "cuda_host_model_mib", "cpu_mapped_model_mib", "cpu_model_mib", "kv0_mib", "kv1_mib", "kv2_mib", "kv_total_mib",
                "rs0_mib", "rs1_mib", "rs2_mib", "compute0_mib", "compute1_mib", "compute2_mib", "compute_host_mib",
                "mtp_device_note", "ple_lazy", "nonple_on_gpu_mib", "nonple_on_host_mib", "expert_on_host_est_mib", "gpu_free_after_load_mib", "args"]


def parse_alloc(logpath):
    txt = open(logpath, errors="replace").read()
    d = {"cuda_model": {}, "kv": {}, "rs": {}, "compute": {}, "host": 0.0, "cpumap": 0.0, "cpu": 0.0, "chost": 0.0, "ple": False, "off": ""}
    # use the last context creation of the main model: take all matches, sums are by device for repeated buffers
    for m in re.finditer(r"load_tensors:\s+CUDA(\d) model buffer size =\s+([\d.]+) MiB", txt):
        d["cuda_model"][int(m.group(1))] = float(m.group(2))
    m = re.search(r"load_tensors:\s+CUDA_Host model buffer size =\s+([\d.]+)", txt); d["host"] = float(m.group(1)) if m else 0.0
    m = re.search(r"load_tensors:\s+CPU_Mapped model buffer size =\s+([\d.]+)", txt); d["cpumap"] = float(m.group(1)) if m else 0.0
    m = re.search(r"load_tensors:\s+CPU model buffer size =\s+([\d.]+)", txt); d["cpu"] = float(m.group(1)) if m else 0.0
    m = re.search(r"offloaded (\d+/\d+) layers to GPU", txt); d["off"] = m.group(1) if m else ""
    d["ple"] = "lazy read enabled" in txt
    for k, pat in (("kv", r"llama_kv_cache:\s+CUDA(\d) KV buffer size =\s+([\d.]+)"), ("rs", r"llama_memory_recurrent:\s+CUDA(\d) RS buffer size =\s+([\d.]+)"),
                   ("compute", r"sched_reserve:\s+CUDA(\d) compute buffer size =\s+([\d.]+)")):
        for m in re.finditer(pat, txt):
            d[k][int(m.group(1))] = d[k].get(int(m.group(1)), 0.0) + float(m.group(2))
    m = re.search(r"sched_reserve:\s+CUDA_Host compute buffer size =\s+([\d.]+)", txt); d["chost"] = float(m.group(1)) if m else 0.0
    return d


def log_alloc(srv, phase, config, gpus, ctx, free_after, csvname="tensor_allocation.csv"):
    d = parse_alloc(f"{ROOT}/logs/server_{srv.tag}.log")
    g = lambda k, i: round(d[k].get(i, 0.0), 1) if i in d[k] else ""
    gpu_model = sum(d["cuda_model"].values())
    row = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "phase": phase, "config": config, "gpus": gpus, "ctx": ctx,
           "offloaded_layers": d["off"], "cuda0_model_mib": g("cuda_model", 0), "cuda1_model_mib": g("cuda_model", 1), "cuda2_model_mib": g("cuda_model", 2),
           "cuda_host_model_mib": d["host"], "cpu_mapped_model_mib": d["cpumap"], "cpu_model_mib": d["cpu"],
           "kv0_mib": g("kv", 0), "kv1_mib": g("kv", 1), "kv2_mib": g("kv", 2), "kv_total_mib": round(sum(d["kv"].values()), 1),
           "rs0_mib": g("rs", 0), "rs1_mib": g("rs", 1), "rs2_mib": g("rs", 2),
           "compute0_mib": g("compute", 0), "compute1_mib": g("compute", 1), "compute2_mib": g("compute", 2), "compute_host_mib": d["chost"],
           "mtp_device_note": "", "ple_lazy": int(d["ple"]), "nonple_on_gpu_mib": round(gpu_model + d["host"], 1),
           # non-PLE weights in host memory = CUDA_Host (pinned; contains token_embd 333.45 MiB, plus any spilled experts)
           # + CPU_Mapped minus the lazily-read PLE tensor (10986.57 MiB) + any plain CPU buffer
           "nonple_on_host_mib": round(d["host"] + max(0.0, d["cpumap"] - (10986.57 if d["ple"] else 0.0)) + d["cpu"], 1),
           "expert_on_host_est_mib": round(max(0.0, d["host"] - 333.45) + max(0.0, d["cpumap"] - (10986.57 if d["ple"] else 0.0)) + d["cpu"], 1),
           "gpu_free_after_load_mib": free_after, "args": " ".join(srv.args)}
    path = f"{RES}/{csvname}"
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ALLOC_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


PT_FIELDS = "timestamp,label,gpu,duration_s,samples,temp_max_c,temp_avg_c,power_avg_w,power_max_w,sm_clock_avg_mhz,util_avg_pct,vram_max_mib,pcie_gen_min,pcie_width_min,throttle_reasons_seen,system_gpu_power_avg_w,system_gpu_power_max_w,new_xid_aer,aborted,exit_code".split(",")


def log_power(srv, label, t_from):
    """Per-config power/thermal summary (benchmark window only) in the gpumon.py CSV layout."""
    w = [(t, d) for t, d in srv.sampler.window if t >= t_from]
    if not w:
        return
    path = f"{RES}/power_thermal.csv"
    new = not os.path.exists(path)
    tot = [sum(v[2] for v in d["g"].values()) for _, d in w]
    with open(path, "a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(PT_FIELDS)
        for i in range(NG):
            xs = [d["g"][i] for _, d in w if i in d["g"]]
            if not xs:
                continue
            wr.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), label, i, round(w[-1][0] - w[0][0], 1), len(xs), max(x[3] for x in xs),
                         round(sum(x[3] for x in xs) / len(xs), 1), round(sum(x[2] for x in xs) / len(xs), 1), max(x[2] for x in xs), "",
                         round(sum(x[1] for x in xs) / len(xs), 1), max(x[0] for x in xs), "", "", "", round(sum(tot) / len(tot), 1), round(max(tot), 1), "", "", ""])


def gpu_free():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
    return "/".join(out)


# ------------------------------------------------------------------ runner
def run(name, args, ctx_list, gpus="0,1,2", reps=3, phase="J2", csvname=DEFAULT_CSV, tests=("needle", "tg"), pos=(0.1, 0.5, 0.9),
        fill_base=0.9, wait=1500, alloc_only=False, extra_body=None, notes=""):
    full = list(args) + (["-lv", "4"] if "-lv" not in args else [])
    for ctx in ctx_list:
        # server context = the tested context unless the args fix -c explicitly
        a = list(full)
        if "-c" not in a:
            a += ["-c", str(ctx)]
        tag = f"{phase}_{name}_{ctx // 1024}k"
        cfg = name
        try:
            with Server(a, tag, visible=gpus, wait=wait) as srv:
                print(f"[{tag}] loaded in {srv.load_s:.0f}s", flush=True)
                time.sleep(3)
                free = gpu_free()
                arow = log_alloc(srv, phase, cfg, gpus, ctx, free)
                print(f"[{tag}] alloc: layers={arow['offloaded_layers']} model_mib=({arow['cuda0_model_mib']},{arow['cuda1_model_mib']},{arow['cuda2_model_mib']}) "
                      f"host={arow['cuda_host_model_mib']} cpu_mapped={arow['cpu_mapped_model_mib']} nonple_host={arow['nonple_on_host_mib']} free={free}", flush=True)
                if alloc_only:
                    continue
                short_tg_test(srv, 50, extra=extra_body)
                t_bench = time.time()
                fill = fill_base + (1000.0 / ctx if fill_base >= 0.9 else 0)
                for rep in range(1, reps + 1):
                    if "needle" in tests:
                        p = pos[(rep - 1) % len(pos)]
                        res = needle_test(srv, ctx, fill, p, max_tokens=150, n_seq=20, extra=extra_body)
                        row = log_j(srv, phase, cfg, gpus, rep, f"needle@{int(p * 100)}", ctx, res, csvname,
                                    f"fill={res['prompt_tokens'] / ctx:.3f} load_s={srv.load_s:.0f} {notes}")
                        print(fmtj(row), flush=True)
                    if "tg" in tests:
                        res = short_tg_test(srv, 200, extra=extra_body)
                        row = log_j(srv, phase, cfg, gpus, rep, "tg_short", ctx, res, csvname, notes)
                        print(fmtj(row), flush=True)
                log_power(srv, f"{phase}:{cfg}:{ctx // 1024}k:gpus={gpus}", t_bench)
        except Exception as ex:
            print(f"[{tag}] FAILED: {ex}", flush=True)
            fr = {k: "" for k in FIELDS}
            fr.update({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "phase": phase, "config": cfg, "gpus": gpus, "test": "startup", "ctx": ctx,
                       "correct": 0, "valid": 0, "notes": f"FAILED: {str(ex)[:200]}", "args": " ".join(a)})
            path = f"{RES}/{csvname}"
            new = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                w.writerow(fr)


if __name__ == "__main__":
    argv = sys.argv[1:]
    opt = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
    name, ctxs, args = argv[0], [int(x) for x in argv[1].split(",")], argv[2].split()
    run(name, args, ctxs, gpus=opt("--gpus", "0,1,2"), reps=int(opt("--reps", 3)), phase=opt("--phase", "J2"),
        csvname=opt("--csv", DEFAULT_CSV), tests=tuple(opt("--tests", "needle,tg").split(",")),
        pos=tuple(float(x) for x in opt("--needle-pos", "0.1,0.5,0.9").split(",")), fill_base=float(opt("--fill", 0.9)),
        alloc_only="--alloc-only" in argv, notes=opt("--notes", ""))
