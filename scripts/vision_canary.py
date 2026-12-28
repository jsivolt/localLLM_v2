#!/usr/bin/env python3
"""Startup correctness canary for the vision instance: 1 image request with a machine-checkable answer."""
import argparse, base64, json, os, sys, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8091); ap.add_argument("--key-file", default=os.path.join(ROOT, "configs/api_key"))
a = ap.parse_args(); key = open(a.key_file).read().strip()
img = base64.b64encode(open(os.path.join(ROOT, "data/phase_l/images/count_shapes_640.png"), "rb").read()).decode()
body = {"model": "qwen4-35b-a3b", "temperature": 0, "max_tokens": 600, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}},
                     {"type": "text", "text": "How many blue squares are in the image? Answer with a single digit."}]}]}
req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json", "Authorization": "Bearer " + key})
try:
    r = json.load(urllib.request.urlopen(req, timeout=120)); txt = r["choices"][0]["message"]["content"].strip()
except Exception as e:
    print("vision canary: request failed:", type(e).__name__); sys.exit(1)
ok = txt.startswith("2"); print(f"vision canary: {'PASS' if ok else 'FAIL'} (answer={txt!r}, prompt_tokens={r['usage']['prompt_tokens']})"); sys.exit(0 if ok else 1)
