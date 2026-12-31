"""Sample GPU util/VRAM and process CPU/RSS once per second.

usage: sampler.py OUT.csv GPU_IDX_LIST(comma) PID_PATTERN DURATION_S
"""
import subprocess, sys, time

out, gpus, pat, dur = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
end = time.time() + dur
with open(out, "w") as f:
    f.write("ts,gpu,util,mem_mib,proc_cpu,proc_rss_mib,sys_ram_used_mib\n")
    while time.time() < end:
        pids = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True).stdout.split()
        cpu = rss = 0.0
        if pids:
            ps = subprocess.run(["ps", "-o", "%cpu=,rss=", "-p", ",".join(pids)], capture_output=True, text=True).stdout.split()
            cpu = sum(float(x) for x in ps[0::2]); rss = sum(float(x) for x in ps[1::2]) / 1024
        ram = int(subprocess.run(["free", "-m"], capture_output=True, text=True).stdout.splitlines()[1].split()[2])
        q = subprocess.run(["nvidia-smi", "-i", gpus, "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.strip().splitlines()
        for line in q:
            i, u, m = [x.strip() for x in line.split(",")]
            f.write(f"{time.time():.1f},{i},{u},{m},{cpu:.1f},{rss:.0f},{ram}\n")
        f.flush()
        time.sleep(1)
