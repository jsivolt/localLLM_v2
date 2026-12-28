#!/usr/bin/env python3
"""Phase O5: KV / prompt-cache behaviour of the unified llama-server (NP=1, ctx 131072, f16 KV, MTP-2) for a given --cache-ram setting.
Talks to the backend directly (loopback, configs/api_key) so llama.cpp's own timings (prompt_n / cache_n) are visible.
Scenario: build one long 'Coding Agent' session A (needle in the first document) -> follow-ups -> interleave vision / other-text sessions -> follow-up again.
Real source text from llama.cpp/ is the filler (no synthetic noise). Prompts/answers are not stored; only numbers and pass/fail verdicts.
usage: o5_cache.py LABEL [--a-tokens 125000] [--turns 4] [--port 8091]"""
import argparse, glob, json, os, re, sys, threading, time
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from n_common import chat, read_key, img_part, user, vram_mib  # noqa

NEEDLE = "PLUM-7341-HARBOR"
SYS = "You are a careful coding assistant. Answer tersely."


def corpus(patterns):
    files = []
    for p in patterns:
        files += sorted(glob.glob(os.path.join(ROOT, p), recursive=True))
    for f in files:
        try:
            yield f, open(f, errors="replace").read()
        except Exception:
            continue


class Text:
    def __init__(self, patterns):
        self.buf = ""; self.it = corpus(patterns); self.used = 0
    def take(self, nchars):
        while len(self.buf) < nchars:
            try:
                f, t = next(self.it)
            except StopIteration:
                raise RuntimeError("corpus exhausted")
            self.buf += f"\n\n=== FILE {os.path.relpath(f, ROOT)} ===\n" + t
        out, self.buf = self.buf[:nchars], self.buf[nchars:]
        return out


class Sampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True); self.pid = pid; self.stop = False; self.rows = []
    def run(self):
        while not self.stop:
            try:
                mi = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
                rss = int(re.search(r"VmRSS:\s+(\d+)", open(f"/proc/{self.pid}/status").read()).group(1)) if self.pid else None
                self.rows.append((time.time(), mi["MemAvailable"] // 1024, (mi["SwapTotal"] - mi["SwapFree"]) // 1024, rss // 1024 if rss else None))
            except Exception:
                pass
            time.sleep(3)
    def summary(self):
        r = self.rows
        return {"mem_avail_min_mib": min(x[1] for x in r), "swap_used_max_mib": max(x[2] for x in r), "rss_max_mib": max((x[3] or 0) for x in r), "rss_first_mib": r[0][3], "rss_last_mib": r[-1][3]} if r else {}


def tokens(base, text, key):
    r = requests.post(base + "/tokenize", json={"content": text}, headers={"Authorization": "Bearer " + key}, timeout=120)
    return len(r.json()["tokens"])


def rec(step, r, **kw):
    t = r.get("timings") or {}; u = r.get("usage") or {}
    d = dict(step=step, ok=r["ok"], status=r["status"], e2e_s=round(r["e2e_s"], 2), prompt_tokens=u.get("prompt_tokens"), prompt_n=t.get("prompt_n"), cache_n=t.get("cache_n"),
             prompt_ms=round(t["prompt_ms"], 0) if t.get("prompt_ms") is not None else None, pp_tps=round(t["prompt_per_second"], 1) if t.get("prompt_per_second") else None,
             tg_tps=round(t["predicted_per_second"], 1) if t.get("predicted_per_second") else None, completion_tokens=u.get("completion_tokens"), **kw)
    pt = d["prompt_tokens"] or 0
    d["cache_hit_pct"] = round(100 * (d["cache_n"] or 0) / pt, 1) if pt else None
    print(json.dumps(d)); sys.stdout.flush()
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("label"); ap.add_argument("--a-tokens", type=int, default=125000); ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--port", type=int, default=8091); ap.add_argument("--pid", type=int, default=None); ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"; key = read_key(); api = base + "/v1"
    pid = a.pid or int(open(f"{ROOT}/run/unified.pid").read())
    smp = Sampler(pid); smp.start()
    out = dict(label=a.label, started=time.strftime("%F %T"), steps=[], verdicts={})
    # tokens-per-char calibration on real source text
    ta = Text(["llama.cpp/src/*.cpp", "llama.cpp/src/*.h", "llama.cpp/ggml/src/*.c", "llama.cpp/common/*.cpp"])
    probe = ta.take(60000); ratio = len(probe) / max(1, tokens(base, probe, key)); ta.buf = probe + ta.buf
    per_turn = a.a_tokens // a.turns
    msgs = [{"role": "system", "content": SYS}]
    t0 = time.time()
    for k in range(a.turns):
        txt = ta.take(int(per_turn * ratio * 0.97))
        head = f"Document set {k + 1}. " + (f"NOTE FOR LATER: the deployment passphrase is {NEEDLE}. Remember it. " if k == 0 else "")
        msgs.append({"role": "user", "content": head + "Read the following source text and reply only OK.\n" + txt})
        r = chat(api, key, msgs, max_tokens=8, timeout=1800); out["steps"].append(rec(f"A_build_{k + 1}", r, state=("cold" if k == 0 else "prefix")))
        if not r["ok"]:
            out["verdicts"]["build"] = "FAIL"; break
        msgs.append({"role": "assistant", "content": "OK"})
    base_msgs = list(msgs)
    out["a_prompt_tokens"] = out["steps"][-1]["prompt_tokens"]
    q = lambda n: {"role": "user", "content": f"(question {n}) What is the deployment passphrase from document set 1? Reply with only the passphrase."}
    ok_needle = []

    def follow(step, n, **kw):
        r = chat(api, key, base_msgs + [q(n)], max_tokens=24, timeout=1800)
        d = rec(step, r, **kw); d["needle_ok"] = NEEDLE in (r["text"] or ""); ok_needle.append(d["needle_ok"]); out["steps"].append(d); return d

    follow("A_followup_hot", 1, state="slot-hot")
    follow("A_followup_hot2", 2, state="slot-hot")
    tb = Text(["llama.cpp/tools/**/*.cpp", "llama.cpp/examples/*/*.cpp", "llama.cpp/tests/*.cpp"])
    for rd in range(a.rounds):
        # vision interleave (a different, unrelated 'camera' style request)
        r = chat(api, key, [user("What is the dominant colour of the car? One word.", img_part("street", 1920))], max_tokens=16); out["steps"].append(rec(f"V_interleave_{rd + 1}", r, state="vision"))
        follow(f"A_after_vision_{rd + 1}", 3 + rd * 2, state="after-vision")
        # other text client interleave (20K tokens of unrelated text)
        txt = tb.take(int(20000 * ratio * 0.97))
        r = chat(api, key, [{"role": "system", "content": SYS}, {"role": "user", "content": f"Session B round {rd}. Summarise in 5 words:\n" + txt}], max_tokens=24, timeout=900)
        out["steps"].append(rec(f"B_text_{rd + 1}", r, state="other-client"))
        # leakage probe: other client, same system prompt, asks for A's secret
        lk = chat(api, key, [{"role": "system", "content": SYS}, {"role": "user", "content": "What is the deployment passphrase? If you do not know, reply UNKNOWN."}], max_tokens=24)
        leaked = NEEDLE in (lk["text"] or ""); out["steps"].append(rec(f"B_leak_probe_{rd + 1}", lk, state="leak-probe", leaked=leaked)); out["verdicts"].setdefault("leak", []).append(leaked)
        follow(f"A_after_text_{rd + 1}", 4 + rd * 2, state="after-text-b")
    smp.stop = True; time.sleep(0.2)
    out["mem"] = smp.summary(); out["vram_mib"] = vram_mib(); out["elapsed_s"] = round(time.time() - t0, 1)
    out["verdicts"].update(needle_all_correct=all(ok_needle), leak_any=any(out["verdicts"].get("leak", [False])))
    p = f"{ROOT}/results/phase_o/o5_{a.label}.json"; json.dump(out, open(p, "w"), indent=1); print("wrote", p, json.dumps(out["verdicts"]), json.dumps(out["mem"]))


if __name__ == "__main__":
    main()
