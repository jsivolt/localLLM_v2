#!/usr/bin/env python3
"""Phase O5 driver: for each --cache-ram value restart the unified llama-server (same NP=1 / MTP-2 / ctx 131072 / f16 KV) and run tools/o5_cache.py.
The Gateway must be stopped first. Resumable (skips labels that already have a result). usage: o5_matrix.py [CACHE_RAM ...]  (default 8192 0 2048 16384)"""
import os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
vals = sys.argv[1:] or ["8192", "0", "2048", "16384"]
env0 = dict(os.environ, NP="1", MTP_N="2", CTX="131072", KV="f16", UB="512", FITT="64", LV="0")
for v in vals:
    label = f"cr{v}"
    if os.path.exists(f"{ROOT}/results/phase_o/o5_{label}.json"):
        print("skip", label, flush=True); continue
    print(time.strftime("%H:%M:%S"), "start server cache-ram", v, flush=True)
    r = subprocess.run([f"{ROOT}/scripts/start_unified_server.sh"], env=dict(env0, CACHE_RAM=v), capture_output=True, text=True)
    print(r.stdout[-300:], r.stderr[-300:], flush=True)
    if r.returncode != 0:
        print("server start failed rc", r.returncode, flush=True); break
    p = subprocess.run([sys.executable, f"{ROOT}/tools/o5_cache.py", label], cwd=ROOT, capture_output=True, text=True)
    open(f"{ROOT}/logs/o5_{label}.log", "w").write(p.stdout + p.stderr)
    print(time.strftime("%H:%M:%S"), "o5_cache rc", p.returncode, p.stdout.strip().splitlines()[-1][:300] if p.stdout.strip() else p.stderr[-300:], flush=True)
    subprocess.run([f"{ROOT}/scripts/stop_unified_server.sh"], capture_output=True)
    time.sleep(8)
print("done", flush=True)
