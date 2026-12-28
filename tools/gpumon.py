#!/usr/bin/env python3
"""Run a command while sampling all GPUs once per second (temp/power/clock/util/PCIe link).
Aborts the command on temp >= LIMIT_C, a new Xid/AER kernel message, or a GPU disappearing.
usage: gpumon.py <label> [--csv results/phase_j/power_thermal.csv] [--limit 83] -- cmd args...
Appends one summary row per GPU to the CSV and exits with the command's status (97 = aborted)."""
import argparse, csv, os, subprocess, sys, threading, time, re

Q = "index,temperature.gpu,power.draw,clocks.sm,utilization.gpu,memory.used,pcie.link.gen.current,pcie.link.width.current,clocks_throttle_reasons.active"


def xid_count():
    try:
        out = subprocess.run(["journalctl", "-k", "--no-pager"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        out = subprocess.run(["dmesg"], capture_output=True, text=True).stdout
    return len(re.findall(r"NVRM: Xid|AER:.*(Corrected|Uncorrected)|fallen off the bus", out))


def sample():
    out = subprocess.run(["nvidia-smi", f"--query-gpu={Q}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=15).stdout
    rows = []
    for l in out.strip().splitlines():
        f = [x.strip() for x in l.split(",")]
        rows.append(f)
    return rows


def num(x):
    try:
        return float(x)
    except Exception:
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--csv", default="results/phase_j/power_thermal.csv")
    ap.add_argument("--limit", type=float, default=83)
    ap.add_argument("--ngpu", type=int, default=3)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    x0 = xid_count()
    stats = {}
    state = {"abort": None, "stop": False}

    def loop():
        n = 0
        while not state["stop"]:
            try:
                rows = sample()
            except Exception as e:
                state["abort"] = f"nvidia-smi failed: {e}"
                return
            if len(rows) < a.ngpu:
                state["abort"] = "GPU count dropped"
                return
            tot = 0.0
            for f in rows:
                i = int(f[0])
                s = stats.setdefault(i, dict(t=[], p=[], c=[], u=[], m=[], gen=[], w=[], thr=set()))
                s["t"].append(num(f[1])); s["p"].append(num(f[2])); s["c"].append(num(f[3]))
                s["u"].append(num(f[4])); s["m"].append(num(f[5])); s["gen"].append(num(f[6])); s["w"].append(num(f[7]))
                s["thr"].add(f[8])
                tot += num(f[2])
                if num(f[1]) >= a.limit:
                    state["abort"] = f"GPU{i} temp {f[1]} C >= {a.limit}"
            stats.setdefault("tot", []).append(tot)
            n += 1
            if n % 10 == 0 and xid_count() > x0:
                state["abort"] = "new Xid/AER kernel message"
            if state["abort"]:
                return
            time.sleep(1)

    th = threading.Thread(target=loop, daemon=True)
    th.start()
    t0 = time.time()
    p = subprocess.Popen(cmd, preexec_fn=os.setsid)
    rc = None
    while rc is None:
        try:
            rc = p.wait(timeout=1)
        except subprocess.TimeoutExpired:
            if state["abort"]:
                import signal
                os.killpg(p.pid, signal.SIGTERM)
                time.sleep(3)
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGKILL)
                rc = 97
    state["stop"] = True
    th.join(timeout=5)
    dur = time.time() - t0
    new_xid = xid_count() - x0
    os.makedirs(os.path.dirname(a.csv), exist_ok=True)
    new = not os.path.exists(a.csv)
    with open(a.csv, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow("timestamp,label,gpu,duration_s,samples,temp_max_c,temp_avg_c,power_avg_w,power_max_w,sm_clock_avg_mhz,util_avg_pct,vram_max_mib,pcie_gen_min,pcie_width_min,throttle_reasons_seen,system_gpu_power_avg_w,system_gpu_power_max_w,new_xid_aer,aborted,exit_code".split(","))
        for i in sorted(k for k in stats if k != "tot"):
            s = stats[i]
            avg = lambda v: round(sum(v) / len(v), 1) if v else ""
            tot = stats["tot"]
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), a.label, i, round(dur, 1), len(s["t"]), max(s["t"]), avg(s["t"]),
                        avg(s["p"]), max(s["p"]), avg(s["c"]), avg(s["u"]), max(s["m"]), min(s["gen"]), min(s["w"]),
                        "|".join(sorted(s["thr"])), avg(tot), max(tot), new_xid, state["abort"] or "", rc])
    if state["abort"]:
        print(f"[gpumon] ABORTED: {state['abort']}", file=sys.stderr)
    sys.exit(rc)


if __name__ == "__main__":
    main()
