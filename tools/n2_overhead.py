#!/usr/bin/env python3
"""N2: gateway overhead. Alternates direct (backend 8091) and via-gateway (8088) requests with identical bodies and max_tokens=1 (so inference time
is ~constant and the difference is the gateway). Also reads the gateway's own X-Gateway-Overhead-Ms header."""
import json, statistics as st, sys, time
import requests
from n_common import *

N = int(sys.argv[1]) if len(sys.argv) > 1 else 150
DIRECT, GW = "http://127.0.0.1:8091/v1", "http://127.0.0.1:8088/v1"
kd, kg = read_key(), gw_key("opencode")
sd, sg = requests.Session(), requests.Session()
body = {"messages": [{"role": "user", "content": "Reply with the single word: ok"}], "max_tokens": 1, "temperature": 0}
vbody = None


def one(sess, url, key, b, stream=False):
    t = time.perf_counter()
    if stream:
        r = sess.post(url + "/chat/completions", headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, data=json.dumps({**b, "stream": True, "max_tokens": 8}), stream=True, timeout=60)
        first = None
        for line in r.iter_lines():
            if line and first is None and (b'"content":"' in line or b'"reasoning_content":"' in line) and b'"content":""' not in line:
                first = time.perf_counter() - t
        return first, time.perf_counter() - t, r.headers
    r = sess.post(url + "/chat/completions", headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, data=json.dumps(b), timeout=60)
    assert r.status_code == 200, r.text[:200]
    return None, time.perf_counter() - t, r.headers


for _ in range(5):
    one(sd, DIRECT, kd, body); one(sg, GW, kg, body)
out = {}
for mode in (sys.argv[2:] or ["nonstream", "stream"]):
    d, g, hdr = [], [], []
    for i in range(N):
        a = one(sd, DIRECT, kd, body, mode == "stream"); b = one(sg, GW, kg, body, mode == "stream")
        idx = 0 if mode == "stream" else 1
        d.append(a[idx]); g.append(b[idx]); hdr.append(float(b[2].get("X-Gateway-Overhead-Ms", "nan")))
        time.sleep(0.05)
    diff = [(y - x) * 1000 for x, y in zip(d, g)]
    out[mode] = {"n": N, "direct_median_ms": st.median(d) * 1000, "gateway_median_ms": st.median(g) * 1000, "added_median_ms": st.median(diff), "added_mean_ms": st.mean(diff),
                 "added_p95_ms": sorted(diff)[int(0.95 * N) - 1], "added_p99_ms": sorted(diff)[int(0.99 * N) - 1], "internal_overhead_median_ms": st.median(hdr),
                 "internal_overhead_p95_ms": sorted(hdr)[int(0.95 * N) - 1], "internal_overhead_max_ms": max(hdr)}
    print(mode, json.dumps({k: round(v, 2) for k, v in out[mode].items()}), flush=True)
    log_row("N2", "gateway-overhead", f"overhead_{mode}", 1, ok=True, r=dict(e2e_s=out[mode]["gateway_median_ms"] / 1000), notes=f"added median {out[mode]['added_median_ms']:.1f}ms p95 {out[mode]['added_p95_ms']:.1f}ms n={N}")
json.dump(out, open(f"{ROOT}/results/phase_n/n2_overhead.json", "w"), indent=1)
