#!/usr/bin/env python3
"""Shared helpers for the Phase N tests (talk to llama-server directly or through the Inference Gateway; same OpenAI wire format)."""
import base64, csv, json, os, sys, threading, time
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = f"{ROOT}/data/phase_l/images"
VID = f"{ROOT}/data/phase_l/videos"
RES_DIR = f"{ROOT}/results/phase_n"
CSV_PATH = f"{RES_DIR}/benchmark_results.csv"
CSV_COLS = ["timestamp", "phase", "config", "test", "rep", "client", "priority", "ok", "status", "queue_wait_s", "ttft_s", "e2e_s",
            "prompt_tokens", "completion_tokens", "pp_tps", "tg_tps", "draft_acc", "vram0_mib", "vram1_mib", "vram2_mib", "notes"]
_lock = threading.Lock()


def read_key(path=None):
    path = path or f"{ROOT}/configs/api_key"
    return open(path).read().strip()


def gw_key(client):
    """Plaintext gateway client key from the 600-permission secrets file (never printed)."""
    import json as _j
    return _j.load(open(f"{ROOT}/configs/gateway_client_keys.json"))[client]


def b64_file(path, mime):
    return f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()


def img_part(name, W=1280):
    return {"type": "image_url", "image_url": {"url": b64_file(f"{IMG}/{name}_{W}.png", "image/png")}}


def vid_part(name):
    return {"type": "video_url", "video_url": {"url": b64_file(f"{VID}/{name}.mp4", "video/mp4")}}


def user(*parts_or_text):
    parts = [{"type": "text", "text": p} if isinstance(p, str) else p for p in parts_or_text]
    return {"role": "user", "content": parts}


def chat(base, key, messages, *, stream=False, max_tokens=256, temperature=0.0, thinking=False, tools=None, schema=None,
         headers=None, timeout=900, extra=None, model="qwen4-35b-a3b"):
    """Returns dict: ok,status,text,reasoning,tool_calls,usage,timings,ttft_s,e2e_s,error,headers,finish."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": bool(thinking)}}
    if tools:
        body["tools"] = tools
    if schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "result", "strict": True, "schema": schema}}
    if stream:
        body["stream"] = True; body["stream_options"] = {"include_usage": True}
    if extra:
        body.update(extra)
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = "Bearer " + key
    h.update(headers or {})
    out = dict(ok=False, status=0, text="", reasoning="", tool_calls=[], usage={}, timings={}, ttft_s=None, e2e_s=0.0, error=None, headers={}, finish=None)
    t0 = time.perf_counter()
    try:
        r = requests.post(base.rstrip("/") + "/chat/completions", headers=h, data=json.dumps(body), stream=stream, timeout=timeout)
        out["status"] = r.status_code; out["headers"] = dict(r.headers)
        if r.status_code != 200:
            out["error"] = r.text[:600]; out["e2e_s"] = time.perf_counter() - t0; return out
        if not stream:
            j = r.json(); c = j["choices"][0]; m = c["message"]
            out.update(text=m.get("content") or "", reasoning=m.get("reasoning_content") or "", tool_calls=m.get("tool_calls") or [],
                       usage=j.get("usage", {}), timings=j.get("timings", {}), finish=c.get("finish_reason"))
        else:
            tcs = {}
            for raw in r.iter_lines(delimiter=b"\n"):
                line = raw.decode("utf-8", errors="replace")
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    break
                j = json.loads(d)
                if j.get("error"):
                    out["error"] = json.dumps(j["error"])[:400]
                if j.get("usage"):
                    out["usage"] = j["usage"]
                if j.get("timings"):
                    out["timings"] = j["timings"]
                for ch in j.get("choices", []):
                    dl = ch.get("delta", {})
                    piece = (dl.get("content") or "") + (dl.get("reasoning_content") or "")
                    for tc in dl.get("tool_calls") or []:
                        t = tcs.setdefault(tc.get("index", 0), {"id": tc.get("id"), "type": "function", "function": {"name": "", "arguments": ""}})
                        if tc.get("id"):
                            t["id"] = tc["id"]
                        f = tc.get("function", {})
                        t["function"]["name"] += f.get("name") or ""; t["function"]["arguments"] += f.get("arguments") or ""
                        piece = piece or "tc"
                    if piece and out["ttft_s"] is None:
                        out["ttft_s"] = time.perf_counter() - t0
                    out["text"] += dl.get("content") or ""; out["reasoning"] += dl.get("reasoning_content") or ""
                    if ch.get("finish_reason"):
                        out["finish"] = ch["finish_reason"]
            out["tool_calls"] = [tcs[k] for k in sorted(tcs)]
        out["ok"] = out["error"] is None
    except requests.RequestException as e:
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    out["e2e_s"] = time.perf_counter() - t0
    return out


def vram_mib():
    import subprocess
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.split()
        return [int(x) for x in o]
    except Exception:
        return [None] * 3


def log_row(phase, config, test, rep=1, *, client="", priority="", ok=None, r=None, queue_wait_s=None, notes="", vram=None):
    os.makedirs(RES_DIR, exist_ok=True)
    t = (r or {}).get("timings", {}) or {}
    u = (r or {}).get("usage", {}) or {}
    dn, da = t.get("draft_n"), t.get("draft_n_accepted")
    v = vram or [None] * 3
    row = dict(timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"), phase=phase, config=config, test=test, rep=rep, client=client, priority=priority,
               ok=int(bool(ok)) if ok is not None else "", status=(r or {}).get("status", ""), queue_wait_s=queue_wait_s if queue_wait_s is not None else "",
               ttft_s=round(r["ttft_s"], 3) if r and r.get("ttft_s") is not None else "", e2e_s=round(r["e2e_s"], 3) if r else "",
               prompt_tokens=u.get("prompt_tokens", ""), completion_tokens=u.get("completion_tokens", ""),
               pp_tps=round(t["prompt_per_second"], 1) if t.get("prompt_per_second") else "", tg_tps=round(t["predicted_per_second"], 1) if t.get("predicted_per_second") else "",
               draft_acc=round(da / dn, 3) if dn else "", vram0_mib=v[0], vram1_mib=v[1], vram2_mib=v[2], notes=notes)
    with _lock:
        new = not os.path.exists(CSV_PATH)
        with open(CSV_PATH, "a", newline="") as f:
            w = csv.DictWriter(f, CSV_COLS)
            if new:
                w.writeheader()
            w.writerow(row)
    return row


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)
