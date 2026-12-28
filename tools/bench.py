#!/usr/bin/env python3
"""Benchmark harness for llama-server (stdlib only).

Every performance row carries a correctness verdict (needle retrieval + arithmetic sequence check);
rows whose correctness check fails are flagged valid=0 and must not be used as results.
"""
import csv, http.client, json, os, random, re, signal, subprocess, sys, threading, time

ROOT = "/home/sihot/localLLM_v2"
LLAMA = f"{ROOT}/llama.cpp/build/bin"
CUDA = f"{ROOT}/tools/cuda-13.0"
MODEL = f"{ROOT}/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
CSV_PATH = f"{ROOT}/results/benchmark_results.csv"
CSV_FIELDS = ["timestamp", "phase", "config", "run", "test", "ctx", "prompt_tokens", "gen_tokens", "pp_tps", "tg_tps",
              "ttft_s", "e2e_s", "draft_n", "draft_acc", "vram0_mib", "vram1_mib", "gpu0_util", "gpu1_util",
              "rss_gib", "cpu_util", "pcie_rx_mbs", "pcie_tx_mbs", "correct", "valid", "notes", "args"]
PORT = 8091


def env():
    e = dict(os.environ)
    e["LD_LIBRARY_PATH"] = f"{CUDA}/lib:{LLAMA}:" + e.get("LD_LIBRARY_PATH", "")
    return e


# ------------------------------------------------------------------ resource sampling
class Sampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.stop_ev = pid, threading.Event()
        self.samples = []  # dicts
        self.dmon = subprocess.Popen(["nvidia-smi", "dmon", "-s", "ut", "-d", "1"], stdout=subprocess.PIPE, text=True,
                                     stderr=subprocess.DEVNULL)
        self.pcie = {}
        threading.Thread(target=self._read_dmon, daemon=True).start()
        self.window = []  # (t, dict) so we can slice

    def _read_dmon(self):
        for line in self.dmon.stdout:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            try:
                self.pcie[int(p[0])] = (float(p[-2]), float(p[-1]))  # rxpci, txpci MB/s
            except Exception:
                pass

    @staticmethod
    def _cpu():
        with open("/proc/stat") as f:
            v = list(map(int, f.readline().split()[1:]))
        idle = v[3] + v[4]
        return sum(v), idle

    def run(self):
        t0, i0 = self._cpu()
        while not self.stop_ev.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
                g = [tuple(int(x) for x in l.split(",")) for l in out]
                t1, i1 = self._cpu()
                cpu = 100.0 * (1 - (i1 - i0) / max(1, t1 - t0)); t0, i0 = t1, i1
                rss = 0.0
                try:
                    for l in open(f"/proc/{self.pid}/status"):
                        if l.startswith("VmRSS"):
                            rss = int(l.split()[1]) / 1048576
                except Exception:
                    pass
                self.window.append((time.time(), {"vram": [x[0] for x in g], "util": [x[1] for x in g], "cpu": cpu, "rss": rss,
                                                  "pcie": dict(self.pcie)}))
            except Exception:
                pass
            time.sleep(0.4)

    def summary(self, t_from):
        w = [d for t, d in self.window if t >= t_from]
        if not w:
            return {}
        n = len(w[0]["vram"])
        mx = lambda f: max(f(d) for d in w)
        avg = lambda f: sum(f(d) for d in w) / len(w)
        s = {"vram": [mx(lambda d, i=i: d["vram"][i]) for i in range(n)],
             "util": [avg(lambda d, i=i: d["util"][i]) for i in range(n)],
             "cpu": avg(lambda d: d["cpu"]), "rss": mx(lambda d: d["rss"])}
        for gi in range(n):
            s[f"rx{gi}"] = mx(lambda d, gi=gi: d["pcie"].get(gi, (0, 0))[0])
            s[f"tx{gi}"] = mx(lambda d, gi=gi: d["pcie"].get(gi, (0, 0))[1])
        return s

    def close(self):
        self.stop_ev.set()
        try:
            self.dmon.terminate()
        except Exception:
            pass


# ------------------------------------------------------------------ server
class Server:
    def __init__(self, args, tag, port=PORT, visible=None, wait=900):
        self.args, self.tag, self.port, self.visible, self.wait = args, tag, port, visible, wait
        self.proc = None

    def start(self):
        e = env()
        if self.visible is not None:
            e["CUDA_VISIBLE_DEVICES"] = self.visible
        cmd = [f"{LLAMA}/llama-server", "-m", MODEL, "--host", "127.0.0.1", "--port", str(self.port), "--jinja",
               "--no-webui", "-np", "1", "--cache-ram", "0"] + self.args
        self.cmd = cmd
        self.log = open(f"{ROOT}/logs/server_{self.tag}.log", "w")
        self.t_start = time.time()
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env=e)
        self.sampler = Sampler(self.proc.pid)
        self.sampler.start()
        deadline = time.time() + self.wait
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self.sampler.close()
                raise RuntimeError(f"server exited rc={self.proc.returncode}; see logs/server_{self.tag}.log")
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
                c.request("GET", "/health")
                r = c.getresponse()
                if r.status == 200:
                    self.load_s = time.time() - self.t_start
                    return self
            except Exception:
                pass
            time.sleep(1)
        self.stop()
        raise RuntimeError("server start timeout")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(30)
            except Exception:
                self.proc.kill()
                self.proc.wait()
        try:
            self.sampler.close()
        except Exception:
            pass

    def __enter__(self):
        return self.start()

    def __exit__(self, *a):
        self.stop()

    # -------------------------------------------------------------- api
    def post(self, path, body, timeout=3600):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        data = r.read()
        if r.status != 200:
            raise RuntimeError(f"{path} -> {r.status}: {data[:300]}")
        return json.loads(data)

    def tokenize(self, text):
        return len(self.post("/tokenize", {"content": text, "add_special": False})["tokens"])

    def chat_stream(self, messages, max_tokens, temperature=0.0, extra=None, timeout=3600):
        body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature, "stream": True,
                "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
        body.update(extra or {})
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        t0 = time.time()
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(f"chat -> {r.status}: {r.read()[:300]}")
        text, ttft, timings, usage, finish = "", None, None, None, None
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            j = json.loads(payload)
            if j.get("timings"):
                timings = j["timings"]
            if j.get("usage"):
                usage = j["usage"]
            for ch in j.get("choices", []):
                d = ch.get("delta", {})
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece and ttft is None:
                    ttft = time.time() - t0
                text += d.get("content") or ""
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
        return {"text": text, "ttft": ttft, "e2e": time.time() - t0, "timings": timings or {}, "usage": usage or {},
                "finish": finish}


# ------------------------------------------------------------------ corpus / prompts
_CORPUS = None


def corpus():
    """Real text: llama.cpp documentation and source, shuffled deterministically."""
    global _CORPUS
    if _CORPUS is None:
        files = []
        for base, _, fs in os.walk(f"{ROOT}/llama.cpp"):
            if "/build" in base or "/.git" in base or "/vendor" in base or "/models/templates" in base:
                continue
            for f in fs:
                if f.endswith((".md", ".cpp", ".h", ".py", ".cu", ".cuh")):
                    files.append(os.path.join(base, f))
        files.sort()
        random.Random(1234).shuffle(files)
        parts = []
        for p in files:
            try:
                t = open(p, encoding="utf-8").read()
            except Exception:
                continue
            if len(t) > 2000:
                parts.append(f"\n\n=== FILE: {os.path.relpath(p, ROOT)} ===\n{t}")
        _CORPUS = parts
    return _CORPUS


def build_text(srv, target_tokens):
    """Return real text of ~target_tokens tokens (measured with the server tokenizer)."""
    parts = corpus()
    sample = "".join(parts[:40])[:300000]
    ratio = len(sample) / max(1, srv.tokenize(sample))
    chars = int(target_tokens * ratio)
    text = "".join(parts)
    while len(text) < chars:
        text += "".join(parts)
    text = text[:chars]
    for _ in range(4):
        n = srv.tokenize(text)
        if abs(n - target_tokens) / target_tokens < 0.01:
            break
        chars = int(chars * target_tokens / n)
        text = "".join(parts)
        while len(text) < chars:
            text += "".join(parts)
        text = text[:chars]
    return text, srv.tokenize(text)


WORDS = ["amber", "falcon", "cobalt", "juniper", "quartz", "meadow", "ember", "harbor", "violet", "sierra", "tundra", "nectar"]


def make_needle(rng):
    proj = "ORCHID-%d" % rng.randint(100, 999)
    code = "%s-%s-%04d" % (rng.choice(WORDS), rng.choice(WORDS), rng.randint(0, 9999))
    return proj, code, f"\n\n[EDITOR NOTE] The catalog reference tag for project {proj} is {code}. Remember it exactly.\n\n"


def insert_at(text, frac, needle):
    pos = int(len(text) * frac)
    nl = text.find("\n", pos)
    pos = nl if nl > 0 else pos
    return text[:pos] + needle + text[pos:]


def seq_ok(s, upto):
    nums = [int(x) for x in re.findall(r"\d+", s)]
    return len(nums) >= upto // 2 and nums[:len(nums)] == list(range(1, len(nums) + 1)) or False


def check_answer(text, code, n_seq):
    """Needle code must appear; the following 1..N sequence must be consistent (after removing the code digits)."""
    found = code.lower() in text.lower()
    rest = text.lower().replace(code.lower(), " ")
    nums = [int(x) for x in re.findall(r"\d+", rest)]
    seq_good = len(nums) >= int(n_seq * 0.8) and nums == list(range(1, len(nums) + 1))
    return found, seq_good


def needle_test(srv, ctx_tokens, fill=0.9, pos=0.5, max_tokens=420, n_seq=100, seed=None, extra=None):
    rng = random.Random(seed if seed is not None else time.time_ns())
    proj, code, needle = make_needle(rng)
    reserve = 900  # question + template + answer headroom
    target = int(ctx_tokens * fill) - reserve
    text, ntok = build_text(srv, target)
    doc = insert_at(text, pos, needle)
    q = (f"{doc}\n\n=== END OF DOCUMENT ===\nTask 1: What is the catalog reference tag for project {proj}? "
         f"Answer in the form 'TAG: <tag>'.\nTask 2: Then write the integers from 1 to {n_seq} separated by commas, nothing else after that.")
    t_from = time.time()
    r = srv.chat_stream([{"role": "user", "content": q}], max_tokens, extra=extra)
    found, seq_good = check_answer(r["text"], code, n_seq)
    tm = r["timings"]
    return {"r": r, "found": found, "seq_ok": seq_good, "t_from": t_from, "prompt_tokens": tm.get("prompt_n", ntok),
            "text": r["text"][:200]}


def short_tg_test(srv, n=200, extra=None):
    t_from = time.time()
    r = srv.chat_stream([{"role": "user", "content": f"Write the integers from 1 to {n} separated by commas, nothing else."}],
                        n * 5, extra=extra)
    nums = [int(x) for x in re.findall(r"\d+", r["text"])]
    ok = nums == list(range(1, n + 1))
    return {"r": r, "found": True, "seq_ok": ok, "t_from": t_from, "prompt_tokens": r["timings"].get("prompt_n", 0), "text": r["text"][:200]}


# ------------------------------------------------------------------ csv
def log_row(srv, phase, config, run, test, ctx, res, notes=""):
    r, tm = res["r"], res["r"]["timings"]
    s = srv.sampler.summary(res["t_from"])
    correct = res["found"] and res["seq_ok"]
    row = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "phase": phase, "config": config, "run": run, "test": test,
           "ctx": ctx, "prompt_tokens": res["prompt_tokens"], "gen_tokens": tm.get("predicted_n", ""),
           "pp_tps": round(tm.get("prompt_per_second", 0), 1), "tg_tps": round(tm.get("predicted_per_second", 0), 2),
           "ttft_s": round(r["ttft"] or 0, 3), "e2e_s": round(r["e2e"], 3), "draft_n": tm.get("draft_n", ""),
           "draft_acc": tm.get("draft_n_accepted", ""),
           "vram0_mib": s.get("vram", ["", ""])[0], "vram1_mib": (s.get("vram", ["", ""]) + [""])[1],
           "gpu0_util": round(s.get("util", [0, 0])[0], 1) if s else "", "gpu1_util": round((s.get("util", [0, 0]) + [0])[1], 1) if s else "",
           "rss_gib": round(s.get("rss", 0), 2), "cpu_util": round(s.get("cpu", 0), 1),
           "pcie_rx_mbs": max(s.get("rx0", 0), s.get("rx1", 0)) if s else "", "pcie_tx_mbs": max(s.get("tx0", 0), s.get("tx1", 0)) if s else "",
           "correct": int(correct), "valid": int(correct), "notes": notes + ("" if correct else f" FAILED(found={res['found']},seq={res['seq_ok']}) out={res['text'][:80]!r}"),
           "args": " ".join(srv.args)}
    new = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def fmt(row):
    return (f"{row['config']} {row['test']} ctx={row['ctx']} pt={row['prompt_tokens']} PP={row['pp_tps']} TG={row['tg_tps']} "
            f"TTFT={row['ttft_s']} e2e={row['e2e_s']} vram=({row['vram0_mib']},{row['vram1_mib']}) rss={row['rss_gib']} "
            f"cpu={row['cpu_util']} correct={row['correct']}" + (f" draft={row['draft_acc']}/{row['draft_n']}" if row["draft_n"] != "" else ""))


# ------------------------------------------------------------------ perplexity
def run_ppl(args, tag, chunks=16, ctx=2048, visible=None):
    """llama-perplexity on wikitext-2 test (first `chunks` chunks); returns (ppl, stderr) or (None, None)."""
    e = env()
    if visible is not None:
        e["CUDA_VISIBLE_DEVICES"] = visible
    cmd = [f"{LLAMA}/llama-perplexity", "-m", MODEL, "-f", f"{ROOT}/data/wikitext-2-raw/wiki.test.raw", "-c", str(ctx),
           "--chunks", str(chunks)] + args
    out = subprocess.run(cmd, capture_output=True, text=True, env=e)
    open(f"{ROOT}/logs/ppl_{tag}.log", "w").write(out.stdout + out.stderr)
    m = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", out.stdout + out.stderr)
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


# ------------------------------------------------------------------ reusable runner
def log_fail(phase, name, ctx, args, err):
    row = {k: "" for k in CSV_FIELDS}
    row.update({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "phase": phase, "config": name, "test": "startup", "ctx": ctx,
                "correct": 0, "valid": 0, "notes": f"FAILED: {str(err)[:200]}", "args": " ".join(args)})
    new = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def run_config(phase, name, args, ctx, runs=3, fill=0.9, visible=None, tests=("needle", "tg"), extra=None, notes=""):
    """Start server with args, run `runs` repetitions of the requested tests, log rows. Returns list of rows."""
    tag = f"{phase}_{name}_{ctx // 1024}k"
    rows = []
    try:
        with Server(args, tag, visible=visible) as srv:
            print(f"[{tag}] loaded in {srv.load_s:.0f}s", flush=True)
            short_tg_test(srv, 50, extra=extra)
            for run in range(1, runs + 1):
                if "needle" in tests:
                    res = needle_test(srv, ctx, fill, 0.5, extra=extra)
                    rows.append(log_row(srv, phase, name, run, "pp_long+needle50", ctx, res, notes + f" load_s={srv.load_s:.0f}"))
                    print(fmt(rows[-1]), flush=True)
                if "tg" in tests:
                    res = short_tg_test(srv, 200, extra=extra)
                    rows.append(log_row(srv, phase, name, run, "tg_short", ctx, res, notes))
                    print(fmt(rows[-1]), flush=True)
    except Exception as ex:
        print(f"[{tag}] FAILED: {ex}", flush=True)
        log_fail(phase, name, ctx, args, ex)
    return rows


def std(dev="CUDA0,CUDA1", sm="layer", ctx=32768, t=6, b=2048, ub=2048, lm="none", extra=None):
    a = ["--device", dev, "--split-mode", sm, "-ngl", "auto", "-c", str(ctx), "-t", str(t), "-b", str(b), "-ub", str(ub),
         "--load-mode", lm, "-fa", "on"]
    return a + (extra or [])
