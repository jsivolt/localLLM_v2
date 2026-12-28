#!/usr/bin/env python3
"""Phase I2: memory bandwidth benchmark (reference STREAM + tools/membw) over thread counts, >=3 repetitions.
usage: phase_i2.py [label]   label (default 'before') is stored in the CSV so Before/After runs can be compared.
Appends to results/phase_i/memory_bandwidth.csv (never overwrites)."""
import csv, glob, os, re, subprocess, sys, threading, time

ROOT = "/home/sihot/localLLM_v2"
CSV_PATH = f"{ROOT}/results/phase_i/memory_bandwidth.csv"
LABEL = sys.argv[1] if len(sys.argv) > 1 else "before"
THREADS = [1, 2, 4, 6, 8, 10, 20]
REPS = 3
FIELDS = ["timestamp", "label", "tool", "bind", "threads", "rep", "kernel", "bw_gbs", "avg_gbs", "min_gbs", "max_gbs",
          "array_mib_each", "cpu_freq_mhz_mean", "cpu_util_pct", "load1_before", "cpu_temp_c", "mem_freq_mts", "notes"]
STREAM_ELEMS = 160_000_000
STREAM_MIB = STREAM_ELEMS * 8 / 1048576
MEMBW_MIB = 1024


def cpu_stat():
    v = [int(x) for x in open("/proc/stat").readline().split()[1:]]
    idle = v[3] + v[4]
    return sum(v), idle


class Sampler(threading.Thread):
    def __init__(self, nthreads):
        super().__init__(daemon=True)
        self.n = nthreads
        self.stop = False
        self.freqs = []

    def run(self):
        files = glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")
        t0 = time.time()
        while not self.stop:
            if time.time() - t0 > 1.0:  # skip allocation / warm-up
                try:
                    f = [int(open(p).read()) for p in files]
                    self.freqs.append(sorted(f)[-self.n:])  # the n fastest logical CPUs = those running the benchmark threads
                except Exception:
                    pass
            time.sleep(0.5)


def run(cmd, env_extra, nthreads):
    env = dict(os.environ)
    env.update(env_extra)
    load1 = float(open("/proc/loadavg").read().split()[0])
    s = Sampler(nthreads)
    t0, i0 = cpu_stat()
    s.start()
    out = subprocess.run(cmd, capture_output=True, text=True, env=env).stdout
    s.stop = True
    s.join()
    t1, i1 = cpu_stat()
    util = 100.0 * (1 - (i1 - i0) / max(1, t1 - t0))
    fl = [sum(x) / len(x) for x in s.freqs]
    freq = sum(fl) / len(fl) / 1000 if fl else ""
    return out, util, freq, load1


def parse_stream_full(out):
    res = {}
    for m in re.finditer(r"^(Copy|Scale|Add|Triad):\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", out, re.M):
        k = m.group(1).lower()
        best = float(m.group(2)) / 1000
        avg_t, min_t, max_t = (float(m.group(i)) for i in (3, 4, 5))
        res[k] = (best, best * min_t / avg_t, best * min_t / max_t, best)
    return res


def parse_membw(out):
    return {k: float(v) for k, v in re.findall(r"(copy|scale|add|triad)=([\d.]+) GB/s", out)}


def main():
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    new = not os.path.exists(CSV_PATH)
    f = open(CSV_PATH, "a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    plan = []
    for bind in ("spread", "unbound"):
        for th in THREADS:
            for rep in range(1, REPS + 1):
                plan.append(("stream", bind, th, rep))
    for th in THREADS:
        for rep in range(1, REPS + 1):
            plan.append(("membw", "spread", th, rep))
    for tool, bind, th, rep in plan:
        env = {"OMP_NUM_THREADS": str(th)}
        if bind == "spread":
            env.update({"OMP_PROC_BIND": "spread", "OMP_PLACES": "threads"})
        else:
            env.update({"OMP_PROC_BIND": "false"})
        if tool == "stream":
            out, util, freq, load1 = run([f"{ROOT}/tools/stream/stream_omp"], env, th)
            ok = "Solution Validates" in out
            rows = {k: (v[0], v[1], v[2], v[3]) for k, v in parse_stream_full(out).items()}
            mib = STREAM_MIB
        else:
            out, util, freq, load1 = run([f"{ROOT}/tools/membw", str(th), str(MEMBW_MIB)], env, th)
            ok = "GB/s" in out
            rows = {k: (v, "", "", "") for k, v in parse_membw(out).items()}
            mib = MEMBW_MIB
        for k, (best, avg, mn, mx) in rows.items():
            w.writerow({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "label": LABEL, "tool": tool, "bind": bind,
                        "threads": th, "rep": rep, "kernel": k, "bw_gbs": round(best, 2),
                        "avg_gbs": round(avg, 2) if avg != "" else "", "min_gbs": round(mn, 2) if mn != "" else "",
                        "max_gbs": round(mx, 2) if mx != "" else "", "array_mib_each": round(mib),
                        "cpu_freq_mhz_mean": round(freq) if freq != "" else "", "cpu_util_pct": round(util, 1),
                        "load1_before": load1, "cpu_temp_c": "NOT AVAILABLE (no root/coretemp)",
                        "mem_freq_mts": "", "notes": "" if ok else "VALIDATION FAILED"})
        f.flush()
        print(f"{tool} {bind} t={th} rep={rep} " + " ".join(f"{k}={v[0]:.1f}" for k, v in rows.items()) +
              f" util={util:.0f}% f={freq if freq == '' else round(freq)}MHz ok={ok}", flush=True)


if __name__ == "__main__":
    main()
