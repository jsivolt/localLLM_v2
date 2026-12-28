#!/usr/bin/env python3
"""Phase O4 live matrix: patrol scene with 3-frame events (camera_b) on 2 cameras, 600 s cells (3 episodes per camera), modes agent/balanced,
CPU 'motion' frames treated as suspect (gateway_o_motion_suspect.yaml) or not (gateway_o_agent.yaml). Restarts only the Gateway (never the model server)."""
import os, subprocess, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/results/phase_o"


def sh(cmd, env=None):
    return subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True, env={**os.environ, **(env or {})})


for cfg, ms in (("gateway_o_agent.yaml", "ms0"), ("gateway_o_motion_suspect.yaml", "ms1")):
    sh("scripts/stop_gateway.sh"); time.sleep(2)
    r = sh("scripts/start_gateway.sh", {"GATEWAY_CONFIG": f"{ROOT}/configs/{cfg}"}); print(cfg, r.stdout.strip(), flush=True)
    for mode in ("agent", "balanced"):
        tag = f"{mode}_{ms}"
        if os.path.exists(f"{OUT}/o_O4_S4_{tag}.json"):
            print("skip", tag, flush=True); continue
        cmd = f"python3 tools/o_mixed.py O4_S4 --tag {tag} --duration 600 --grace 20 --mode {mode} --scene patrol --coding 1 --cameras 2 --notes O4"
        print(time.strftime("%H:%M:%S"), cmd, flush=True)
        r = sh(cmd); open(f"{ROOT}/logs/o4_{tag}.log", "w").write(r.stdout + r.stderr); print(time.strftime("%H:%M:%S"), "done rc", r.returncode, flush=True)
