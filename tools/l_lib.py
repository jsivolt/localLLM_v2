#!/usr/bin/env python3
"""Phase L helpers: vision llama-server lifecycle, log-derived vision timings, resource sampling, CSV logging.
Test servers run on 127.0.0.1:8091 without an API key (loopback only). Production (8090) is never touched."""
import csv, os, re, signal, subprocess, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bench                                   # reuse Sampler (nvidia-smi + dmon PCIe + /proc)
from vision_api_client import VisionClient, ChatResult

ROOT = bench.ROOT
MODEL = bench.MODEL
MMPROJ = f"{ROOT}/models/mmproj/mmproj-F16.gguf"
CSV = f"{ROOT}/results/phase_l/benchmark_results.csv"
FIELDS = ["timestamp", "phase", "config", "test", "res", "rep", "image_tokens", "prompt_tokens", "completion_tokens", "ok", "score",
          "pre_encode_ms", "vision_encode_ms", "img_decode_ms", "ttft_s", "e2e_s", "pp_tps", "tg_tps", "draft_acc",
          "vram0_mib", "vram1_mib", "vram2_mib", "util0", "util1", "util2", "rss_gib", "cpu_util", "pcie_rx_mbs", "pcie_tx_mbs", "notes"]
PORT = 8091


def tsec(line):
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) ", line)
    if not m:
        return None
    mi, s, ms, us = map(int, m.groups())
    return mi * 60 + s + ms / 1e3 + us / 1e6


class VServer:
    """cfg keys: gpus ("CUDA0,CUDA1,CUDA2"), ctx, kv (f16|q8_0|q4_0), ub, b, mtp (0=off), mmproj (bool), mmdev, ts, extra (list), tag,
    cache_ram, np_, visible (CUDA_VISIBLE_DEVICES), verbose (default True: -lv 4 for vision timing lines)."""

    def __init__(self, tag, gpus="CUDA0,CUDA1,CUDA2", ctx=32768, kv="f16", ub=2048, b=2048, mtp=0, mmproj=True, mmdev=None,
                 ts=None, extra=(), cache_ram=0, visible=None, verbose=True, ngl="auto", fitt="64", threads=6):
        self.tag = tag
        a = ["-m", MODEL, "--alias", "qwen4-35b-a3b", "--device", gpus, "--split-mode", "layer", "-ngl", ngl, "-fitt", fitt,
             "-c", str(ctx), "-t", str(threads), "-b", str(b), "-ub", str(ub), "--load-mode", "none", "-fa", "on", "-np", "1",
             "--cache-ram", str(cache_ram)]
        if kv != "f16":
            a += ["-ctk", kv, "-ctv", kv]
        if mtp:
            a += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(mtp)]
        if ts:
            a += ["-ts", ts]
        if mmproj:
            a += ["--mmproj", MMPROJ]
            if mmdev:
                a += ["-mmdev", mmdev]
        if verbose:
            a += ["-lv", "4"]
        a += list(extra)
        self.args, self.visible, self.proc = a, visible, None
        self.log_path = f"{ROOT}/logs/l_{tag}.log"
        self.client = VisionClient(f"http://127.0.0.1:{PORT}/v1", api_key="none", timeout=1200)

    def start(self, wait=900):
        e = bench.env()
        if self.visible is not None:
            e["CUDA_VISIBLE_DEVICES"] = self.visible
        cmd = [f"{bench.LLAMA}/llama-server"] + self.args + ["--host", "127.0.0.1", "--port", str(PORT), "--jinja", "--no-webui"]
        self.cmd = cmd
        self.logf = open(self.log_path, "w")
        t0 = time.time()
        self.proc = subprocess.Popen(cmd, stdout=self.logf, stderr=subprocess.STDOUT, env=e)
        self.sampler = bench.Sampler(self.proc.pid)
        self.sampler.start()
        while time.time() - t0 < wait:
            if self.proc.poll() is not None:
                self.sampler.close()
                raise RuntimeError(f"server exited rc={self.proc.returncode}; tail: " + self.tail(8))
            if self.client.health():
                self.load_s = time.time() - t0
                time.sleep(1.5)
                return self
            time.sleep(1)
        self.stop()
        raise RuntimeError("server start timeout")

    def tail(self, n=10):
        try:
            return " | ".join(l.strip()[:160] for l in open(self.log_path).read().splitlines()[-n:])
        except Exception:
            return ""

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(40)
            except Exception:
                self.proc.kill(); self.proc.wait()
        try:
            self.sampler.close()
        except Exception:
            pass
        time.sleep(2)

    def __enter__(self):
        return self.start()

    def __exit__(self, *a):
        self.stop()

    # ---- log helpers
    def log_mark(self):
        self.logf.flush()
        return os.path.getsize(self.log_path)

    def log_since(self, off):
        self.logf.flush()
        with open(self.log_path, "rb") as f:
            f.seek(off)
            return f.read().decode("utf-8", "replace").splitlines()

    def vision_timing(self, lines):
        """From -lv 4 server log lines of ONE request -> dict(image_tokens, pre_encode_ms, vision_encode_ms, img_decode_ms, n_images)."""
        t_launch = t_enc = None
        enc_ms = dec_ms = 0.0
        toks = n_img = 0
        pending = None
        for l in lines:
            t = tsec(l)
            if "processing task" in l and t_launch is None:
                t_launch = t
            elif "encoding mtmd batch" in l:
                if t_enc is None:
                    t_enc = t
                pending = t
            elif "decoding image batch" in l:
                m = re.search(r"n_tokens_batch = (\d+)", l)
                toks += int(m.group(1)) if m else 0
                n_img += 1
                if pending is not None and t is not None:
                    enc_ms += (t - pending) * 1e3
                    pending = None
            elif "image decoded" in l:
                m = re.search(r"in (\d+) ms", l)
                dec_ms += float(m.group(1)) if m else 0
        pre = (t_enc - t_launch) * 1e3 if (t_enc is not None and t_launch is not None) else None
        return {"image_tokens": toks, "pre_encode_ms": pre, "vision_encode_ms": enc_ms if n_img else None,
                "img_decode_ms": dec_ms if n_img else None, "n_images": n_img}

    def gpu_idle_mib(self):
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        return [int(x) for x in out.split()]

    # ---- request with full metrics
    def ask(self, prompt, images=(), videos=(), messages=None, stream=True, max_tokens=256, thinking=False, schema=None,
            max_side=None, cache_prompt=False, extra=None, **kw):
        off = self.log_mark()
        t_from = time.time()
        ex = {"cache_prompt": cache_prompt}
        ex.update(extra or {})
        r = self.client.chat(prompt, images, videos=videos, messages=messages, stream=stream, max_tokens=max_tokens, thinking=thinking,
                             json_schema=schema, max_side=max_side, extra=ex, **kw)
        time.sleep(0.25)
        v = self.vision_timing(self.log_since(off))
        s = self.sampler.summary(t_from)
        t = r.timings or {}
        m = {"ok": int(r.ok), "image_tokens": v["image_tokens"], "pre_encode_ms": v["pre_encode_ms"], "vision_encode_ms": v["vision_encode_ms"],
             "img_decode_ms": v["img_decode_ms"], "prompt_tokens": r.usage.get("prompt_tokens"), "completion_tokens": r.usage.get("completion_tokens"),
             "ttft_s": r.ttft_s, "e2e_s": r.e2e_s, "pp_tps": t.get("prompt_per_second"), "tg_tps": t.get("predicted_per_second"),
             "draft_acc": (t.get("draft_n_accepted", 0) / t["draft_n"]) if t.get("draft_n") else None}
        for i in range(3):
            if s:
                m[f"vram{i}_mib"] = s["vram"][i] if i < len(s["vram"]) else None
                m[f"util{i}"] = round(s["util"][i], 1) if i < len(s["util"]) else None
        if s:
            m["rss_gib"] = round(s["rss"], 2); m["cpu_util"] = round(s["cpu"], 1)
            m["pcie_rx_mbs"] = max([s.get(f"rx{g}", 0) for g in range(3)]); m["pcie_tx_mbs"] = max([s.get(f"tx{g}", 0) for g in range(3)])
        return r, m


def log_row(phase, config, test, res, rep, m, score=None, notes=""):
    os.makedirs(os.path.dirname(CSV), exist_ok=True)
    new = not os.path.exists(CSV)
    row = {k: "" for k in FIELDS}
    row.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if k in FIELDS and v is not None})
    row.update({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "phase": phase, "config": config, "test": test, "res": res, "rep": rep,
                "score": "" if score is None else round(score, 3), "notes": notes})
    with open(CSV, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row
