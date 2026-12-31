"""usage: bench_config.py NAME VISIBLE TALKER_DEV GPU_SAMPLE_LIST -- run.py args..."""
import os, subprocess, sys, time, signal
from pathlib import Path
LAB = Path("/home/sihot/localLLM_v2/llada-live-lab"); R = LAB / "results" / "bench"; R.mkdir(parents=True, exist_ok=True)
name, vis, tdev, gpus = sys.argv[1:5]; extra = sys.argv[6:]
env = dict(os.environ, CUDA_VISIBLE_DEVICES=vis, HF_HUB_OFFLINE="1")
py = sys.executable; root = os.environ["GGUF_ROOT"]
prof = extra[extra.index("--talker-profile") + 1]
subprocess.run([py, str(LAB / "scripts/rtf_bench.py"), root, tdev, prof, str(R / f"{name}_rtf.json")], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
log = open(R / f"{name}_server.log", "w")
srv = subprocess.Popen([py, str(LAB / "repo/gguf/run.py"), "--model-root", root, "--web", "--port", "18884", *extra], env=env, stdout=log, stderr=subprocess.STDOUT)
for _ in range(240):
    time.sleep(1)
    if "Open http" in open(R / f"{name}_server.log").read(): break
else:
    srv.kill(); sys.exit("server did not start")
smp = subprocess.Popen([py, str(LAB / "scripts/sampler.py"), str(R / f"{name}_res.csv"), gpus, f"--port 18884.*{name}-marker|run.py --model-root.*--port 18884", "3000"], env=env)
subprocess.run([py, str(LAB / "scripts/ws_client.py"), "18884", str(R / f"{name}_ws.jsonl"), "900", "--pattern", "qa,barge_voice,barge_manual", "--count", "18"], env=env)
smp.terminate(); srv.terminate(); srv.wait(30)
