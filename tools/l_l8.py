#!/usr/bin/env python3
"""Phase L8: OpenAI-compatible vision API validation against a server started with scripts/start_vision_server.sh (API key, loopback).
Env: L8_URL=http://127.0.0.1:8091  L8_STAB=150 (consecutive requests)   Key from configs/api_key (never printed)."""
import base64, http.server, io, json, os, socket, statistics as st, subprocess, sys, threading, time
import requests
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vision_api_client import VisionClient, image_part, _find_key
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = f"{ROOT}/data/phase_l/images"
BASE = os.environ.get("L8_URL", "http://127.0.0.1:8091")
KEY = _find_key(None)
H = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
RES = []


def rec(name, ok, detail=""):
    RES.append({"test": name, "ok": bool(ok), "detail": str(detail)[:300]})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {str(detail)[:200]}", flush=True)


def post(body, headers=None, timeout=300, path="/v1/chat/completions", raw=None):
    t0 = time.perf_counter()
    r = requests.post(BASE + path, headers=headers or H, data=raw if raw is not None else json.dumps(body), timeout=timeout)
    return r, time.perf_counter() - t0


def msg(text, *imgs):
    return {"role": "user", "content": [image_part(i) if not isinstance(i, dict) else i for i in imgs] + [{"type": "text", "text": text}]}


def base(msgs, **kw):
    b = {"model": "qwen4-35b-a3b", "messages": msgs, "max_tokens": 120, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    b.update(kw)
    return b


def jtxt(r):
    return r.json()["choices"][0]["message"]["content"]


def vram():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return [int(x) for x in o.split()]


def main():
    # ---- health / models / auth
    r = requests.get(BASE + "/health", timeout=10); rec("GET /health (no key)", r.status_code == 200, f"{r.status_code} {r.text[:60]}")
    r = requests.get(BASE + "/v1/models", headers=H, timeout=10); ids = [m["id"] for m in r.json().get("data", [])] if r.ok else []
    rec("GET /v1/models (key)", r.status_code == 200 and "qwen4-35b-a3b" in ids, f"{r.status_code} ids={ids}")
    r = requests.get(BASE + "/v1/models", timeout=10); rec("GET /v1/models (no key) rejected", r.status_code == 401, r.status_code)
    r = requests.get(BASE + "/v1/models", headers={"Authorization": "Bearer wrong-key"}, timeout=10); rec("GET /v1/models (wrong key) rejected", r.status_code == 401, r.status_code)
    r, _ = post(base([msg("hi")]), headers={"Content-Type": "application/json"}); rec("POST chat (no key) rejected", r.status_code == 401, r.status_code)
    props = requests.get(BASE + "/props", headers=H, timeout=10).json(); rec("/props modalities", props.get("modalities", {}).get("vision") is True, props.get("modalities"))
    # ---- text only
    r, dt = post(base([{"role": "user", "content": "What is the capital of France? One word."}], max_tokens=16))
    rec("text-only chat", r.ok and "paris" in jtxt(r).lower(), f"{dt:.2f}s '{jtxt(r)[:40] if r.ok else r.text[:80]}'")
    # ---- base64 single image
    r, dt = post(base([msg("How many blue squares are in this image? Answer with a digit only.", f"{IMG}/count_shapes_1280.png")], max_tokens=8))
    rec("base64 image", r.ok and "2" in jtxt(r), f"{dt:.2f}s '{jtxt(r)[:20] if r.ok else r.text[:80]}' usage={r.json().get('usage') if r.ok else ''}")
    # ---- image URL (local http server, loopback) and public https
    class Q(http.server.SimpleHTTPRequestHandler):
        def __init__(s, *a, **k): super().__init__(*a, directory=IMG, **k)
        def log_message(s, *a): pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Q); port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    r, dt = post(base([msg("How many blue squares? digit only.", {"type": "image_url", "image_url": {"url": f"http://127.0.0.1:{port}/count_shapes_640.png"}})], max_tokens=8))
    rec("image_url http://127.0.0.1 (loopback server)", r.ok and "2" in jtxt(r), f"HTTP {r.status_code} {jtxt(r)[:20] if r.ok else r.text[:160]}")
    srv.shutdown()
    r, dt = post(base([msg("Describe this image in one short sentence.", {"type": "image_url", "image_url": {"url": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/280px-PNG_transparency_demonstration_1.png"}})], max_tokens=40), timeout=120)
    rec("image_url https public", r.ok, f"HTTP {r.status_code} {(jtxt(r)[:80] if r.ok else r.text[:160])} [outbound fetch by server; informational]")
    # ---- multi image
    r, dt = post(base([msg("Image 1 and image 2: which image has a car? Answer '1' or '2' only.", f"{IMG}/landscape_640.png", f"{IMG}/street_640.png")], max_tokens=8))
    rec("multiple images", r.ok and "2" in jtxt(r), f"{dt:.2f}s '{jtxt(r)[:20] if r.ok else r.text[:80]}'")
    # ---- streaming
    t0 = time.perf_counter(); first = None; n = 0; usage = None; text = ""
    r = requests.post(BASE + "/v1/chat/completions", headers=H, data=json.dumps(base([msg("Describe this image in two sentences.", f"{IMG}/landscape_1280.png")], max_tokens=80, stream=True, stream_options={"include_usage": True})), stream=True, timeout=300)
    for raw_line in r.iter_lines(delimiter=b"\n"):
        line = raw_line.decode("utf-8", errors="replace")
        if not line.startswith("data:") or line.strip() == "data: [DONE]": continue
        j = json.loads(line[5:])
        if j.get("usage"): usage = j["usage"]
        for ch in j.get("choices", []):
            c = ch.get("delta", {}).get("content")
            if c:
                n += 1; text += c
                if first is None: first = time.perf_counter() - t0
    rec("streaming SSE", r.ok and n > 5 and first is not None, f"TTFT={first and round(first, 2)}s chunks={n} usage={usage is not None} chars={len(text)}")
    # ---- JSON structured output
    schema = {"type": "object", "properties": {"blue_squares": {"type": "integer"}, "red_circles": {"type": "integer"}}, "required": ["blue_squares", "red_circles"], "additionalProperties": False}
    r, dt = post(base([msg("Count the blue squares and red circles.", f"{IMG}/count_shapes_1280.png")], max_tokens=60, response_format={"type": "json_schema", "json_schema": {"name": "c", "strict": True, "schema": schema}}))
    try:
        j = json.loads(jtxt(r)); ok = j == {"blue_squares": 2, "red_circles": 3}
    except Exception:
        j, ok = None, False
    rec("JSON schema structured output", ok, f"{dt:.2f}s {j}")
    r, dt = post(base([msg("Return JSON with key 'objects' listing objects you see.", f"{IMG}/street_640.png")], max_tokens=100, response_format={"type": "json_object"}))
    try: json.loads(jtxt(r)); okj = True
    except Exception: okj = False
    rec("response_format json_object", r.ok and okj, jtxt(r)[:80] if r.ok else r.text[:100])
    # ---- multi-turn visual conversation
    m1 = msg("How many red circles are in the image? digit only.", f"{IMG}/count_shapes_1280.png")
    r1, _ = post(base([m1], max_tokens=8)); a1 = jtxt(r1)
    r2, _ = post(base([m1, {"role": "assistant", "content": a1}, {"role": "user", "content": "And how many blue squares? digit only."}], max_tokens=8)); a2 = jtxt(r2)
    r3, _ = post(base([m1, {"role": "assistant", "content": a1}, {"role": "user", "content": "And how many blue squares? digit only."}, {"role": "assistant", "content": a2}, {"role": "user", "content": "What was the sum of the two numbers you gave? digit only."}], max_tokens=8)); a3 = jtxt(r3)
    rec("multi-turn visual conversation", "3" in a1 and "2" in a2 and "5" in a3, f"answers {a1!r} {a2!r} {a3!r}")
    # ---- thinking
    r, dt = post(base([msg("How many blue squares are in the image?", f"{IMG}/count_shapes_640.png")], max_tokens=1200, chat_template_kwargs={"enable_thinking": True}))
    m = r.json()["choices"][0]["message"] if r.ok else {}
    rec("thinking mode returns reasoning_content", r.ok and bool(m.get("reasoning_content")) and "2" in (m.get("content") or ""), f"{dt:.1f}s reasoning_chars={len(m.get('reasoning_content') or '')} answer={(m.get('content') or '')[:40]!r}")
    # ---- error handling
    bad = [("malformed JSON body", dict(raw="{not json")),
           ("missing messages", dict(body={"model": "x"})),
           ("empty messages", dict(body=base([]))),
           ("invalid base64 image", dict(body=base([msg("x", {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA!!!"}})]))),
           ("non-image bytes as image", dict(body=base([msg("x", {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b"this is not an image" * 50).decode()}})]))),
           ("unreachable image URL", dict(body=base([msg("x", {"type": "image_url", "image_url": {"url": "http://127.0.0.1:9/none.png"}})]))),
           ("file:// image URL (local file read must be refused)", dict(body=base([msg("x", {"type": "image_url", "image_url": {"url": "file:///etc/hostname"}})]))),
           ("invalid role", dict(body=base([{"role": "banana", "content": "hi"}])))]
    for name, kw in bad:
        try:
            r, dt = post(kw.get("body"), raw=kw.get("raw"), timeout=60)
            rec(f"error handling: {name}", 400 <= r.status_code < 500, f"HTTP {r.status_code} {r.text[:100]}")
        except Exception as e:
            rec(f"error handling: {name}", False, repr(e))
    ok = requests.get(BASE + "/health", timeout=10).status_code == 200
    rec("server alive after error requests", ok)
    # ---- oversize
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    for label, (w, h) in (("8000x6000 px (48 MP)", (8000, 6000)), ("16000x12000 px (192 MP)", (16000, 12000))):
        im = Image.effect_noise((w, h), 40).convert("RGB") if False else Image.new("RGB", (w, h), (30, 90, 160))
        from PIL import ImageDraw
        d = ImageDraw.Draw(im); d.rectangle([w // 4, h // 4, w // 2, h // 2], fill=(220, 30, 30)); buf = io.BytesIO(); im.save(buf, "PNG"); b = buf.getvalue()
        t0 = time.perf_counter()
        try:
            r, dt = post(base([msg("What colour is the large rectangle? One word.", {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}})], max_tokens=8), timeout=300)
            rec(f"oversized image {label} ({len(b) / 1e6:.1f} MB PNG)", r.status_code in (200, 400, 413, 422) , f"HTTP {r.status_code} {dt:.1f}s {(jtxt(r) if r.ok else r.text[:120])!r}")
        except Exception as e:
            rec(f"oversized image {label}", False, repr(e))
    ok = requests.get(BASE + "/health", timeout=10).status_code == 200
    rec("server alive after oversize requests", ok)
    # ---- concurrent requests (single slot -> queued)
    outs = []
    def one(i):
        r, dt = post(base([msg("How many blue squares? digit only.", f"{IMG}/count_shapes_640.png")], max_tokens=8)); outs.append((r.status_code, dt, jtxt(r) if r.ok else ""))
    ts = [threading.Thread(target=one, args=(i,)) for i in range(4)]; t0 = time.perf_counter()
    [t.start() for t in ts]; [t.join() for t in ts]
    rec("4 concurrent image requests (-np 1, queued)", all(o[0] == 200 and "2" in o[2] for o in outs), f"total {time.perf_counter() - t0:.1f}s statuses={[o[0] for o in outs]}")
    # ---- consecutive-request stability
    N = int(os.environ.get("L8_STAB", "150"))
    v0 = vram(); lat = []; fails = 0
    imgs = [("count_shapes_640", "How many blue squares? digit only.", "2"), ("count_shapes_1280", "How many red circles? digit only.", "3"), ("count_shapes_1920", "How many green triangles? digit only.", "4")]
    for i in range(N):
        if i % 4 == 3:
            r, dt = post(base([{"role": "user", "content": "What is 17 + 25? digit(s) only."}], max_tokens=8)); good = r.ok and "42" in jtxt(r)
        else:
            nm, q, ans = imgs[i % 3]; r, dt = post(base([msg(q, f"{IMG}/{nm}.png")], max_tokens=8)); good = r.ok and ans in jtxt(r)
        lat.append(dt); fails += 0 if good else 1
    v1 = vram()
    rec(f"{N} consecutive mixed requests", fails == 0, f"failures={fails} latency mean={st.mean(lat):.2f}s p95={sorted(lat)[int(0.95 * len(lat)) - 1]:.2f}s max={max(lat):.2f}s first10={st.mean(lat[:10]):.2f}s last10={st.mean(lat[-10:]):.2f}s VRAM before={v0} after={v1}")
    json.dump(RES, open(f"{ROOT}/results/phase_l/l8_results.json", "w"), indent=1)
    print(f"\nSUMMARY: {sum(r['ok'] for r in RES)}/{len(RES)} passed")


if __name__ == "__main__":
    main()
