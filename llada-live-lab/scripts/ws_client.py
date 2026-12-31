"""Real-time WebSocket client for the LLaDA-Live web demo (loopback only).

Streams 400 ms PCM frames paced in real time, simulates browser playback acks,
and records latency / interruption metrics to a JSONL file.

usage: ws_client.py PORT OUT.jsonl DURATION_S [--pattern qa,barge_voice,barge_manual] [--prompt-preset ...]
"""
import argparse, asyncio, base64, collections, itertools, json, math, time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import websockets

AUDIO = Path("/home/sihot/localLLM_v2/llada-live-lab/audio")
S = 6400
QS = ["q1", "q2", "q3"]
TICK = 0.4


def load(name):
    w, r = sf.read(AUDIO / f"{name}.wav", dtype="float32", always_2d=True)
    w = w.mean(1)
    g = gcd(r, 16000)
    w = resample_poly(w, 16000 // g, r // g).astype("float32")
    w = w / max(1e-6, np.abs(w).max()) * 0.5
    w = np.pad(w, (0, (-len(w)) % S))
    return list(w.reshape(-1, S))


class Client:
    def __init__(self, ws, log):
        self.ws, self.log = ws, log
        self.feed = collections.deque()
        self.events = asyncio.Queue()
        self.epoch = 0
        self.sent = {}
        self.t0 = {}
        self.speech_end = None      # time the last user-speech frame was sent
        self.last_audio = 0.0
        self.chunk_lat = []
        self.stop = False
        self.audio_log = []         # (t, epoch)
        self.cancel_log = []        # (t, reason)
        self.first_audio_t = None
        self.speech_finished = asyncio.Event()
        self.audio_started = asyncio.Event()
        self.cancelled = asyncio.Event()

    def rec(self, **kw):
        kw["t"] = time.monotonic()
        self.log.write(json.dumps(kw, ensure_ascii=False) + "\n"); self.log.flush()

    async def sender(self):
        nxt = time.monotonic()
        while not self.stop:
            nxt += TICK
            if self.feed:
                kind, frame = self.feed.popleft()
                data = frame.astype("<f4").tobytes()
                if kind == "first":
                    self.speech_start = time.monotonic()
                if kind == "last":
                    self.speech_end = time.monotonic()
            else:
                data = b"\0"
            await self.ws.send(data)
            await asyncio.sleep(max(0, nxt - time.monotonic()))

    async def player(self):
        """Ack playback at real-time 24 kHz for packets received."""
        while not self.stop:
            now = time.monotonic()
            for sid, (ep, start, total) in list(self.t0.items()):
                if ep != self.epoch:
                    self.t0.pop(sid); continue
                played = min(total, int((now - start) * 24000))
                await self.ws.send(json.dumps(dict(type="playback", speech_id=sid, epoch=ep, played_samples=played)))
            await asyncio.sleep(0.05)

    async def reader(self):
        async for m in self.ws:
            now = time.monotonic()
            d = json.loads(m)
            k = d["type"]
            if k == "chunk":
                self.chunk_lat.append(d["latency_ms"])
                self.rec(ev="chunk", seq=d["seq"], state=d["state"], lat=d["latency_ms"], q=d["queue_ms"], eos=d["turn_eos"], deleg=d["delegations"])
            elif k == "audio_packet":
                p = d["packet"]
                if p["type"] == "audio":
                    sid = p["speech_id"]
                    ep, st, _ = self.t0.get(sid, (p["epoch"], now, 0))
                    self.t0[sid] = (ep, st, p["audio_samples_end"])
                    self.last_audio = now
                    if self.first_audio_t is None:
                        self.first_audio_t = now
                        self.audio_started.set()
                        self.rec(ev="first_audio", ttfa=(now - self.speech_end) if self.speech_end else None)
                    self.audio_log.append((now, p["epoch"]))
            elif k == "cancel_audio":
                self.epoch = d["epoch"]
                self.cancel_log.append((now, d["reason"]))
                self.cancelled.set()
                self.rec(ev="cancel", reason=d["reason"], epoch=d["epoch"])
            elif k == "speech_finished":
                self.speech_finished.set(); self.rec(ev="speech_finished")
            elif k == "text":
                self.rec(ev="text", text=d["text"])
            elif k == "task":
                self.rec(ev="task", task=d["task"])
            elif k in ("error", "call_error"):
                self.rec(ev="error", msg=d)
            elif k not in ("accepted", "ready", "speech_started", "input_settings"):
                self.rec(ev=k)

    def say(self, name):
        frames = load(name)
        self.audio_started.clear(); self.speech_finished.clear(); self.first_audio_t = None; self.speech_end = None
        for i, f in enumerate(frames):
            self.feed.append(("last" if i == len(frames) - 1 else "first" if i == 0 else "s", f))
        return len(frames)

    async def wait(self, ev, timeout):
        try:
            await asyncio.wait_for(ev.wait(), timeout); return True
        except asyncio.TimeoutError:
            return False


async def scenario(c, kind, lang, n):
    other = "en" if lang == "zh" else "zh"
    q = f"{lang}_{QS[n % len(QS)]}"
    q2 = f"{other}_{QS[(n + 1) % len(QS)]}"
    c.rec(ev="scenario", kind=kind, q=q, q2=q2)
    c.say(q)
    ok = await c.wait(c.audio_started, 25)
    res = dict(ev="result", kind=kind, q=q, ok_first_audio=ok)
    if ok:
        res["ttfa"] = c.first_audio_t - c.speech_end if c.speech_end else None
    if kind == "qa":
        res["finished"] = await c.wait(c.speech_finished, 40)
    elif ok:
        await asyncio.sleep(1.2)            # let it speak a bit
        n_before = len(c.audio_log)
        c.cancelled.clear()
        if kind == "barge_manual":
            ti = time.monotonic()
            await c.ws.send(json.dumps(dict(type="interrupt")))
        else:
            c.speech_start = None
            c.say(f"{lang}_stop")           # user speaks over the model
            while c.speech_start is None:
                await asyncio.sleep(0.01)
            ti = c.speech_start
        got = await c.wait(c.cancelled, 12)
        tc = c.cancel_log[-1][0] if got else None
        res.update(interrupt_ok=got, interrupt_latency=(tc - ti) if got else None,
                   interrupt_reason=c.cancel_log[-1][1] if got else None)
        # no stale-epoch audio after cancel
        res["stale_audio_after_cancel"] = sum(1 for t, e in c.audio_log if tc and t > tc + 0.05 and e < c.epoch) if got else None
        await asyncio.sleep(1.0)
        if kind == "barge_voice":
            # allow the stop utterance to drain, then ask a follow-up in the other language
            while c.feed:
                await asyncio.sleep(0.1)
        c.say(q2)
        res["resumed"] = await c.wait(c.audio_started, 25)
        if res["resumed"]:
            res["resume_latency"] = c.first_audio_t - c.speech_end
        await c.wait(c.speech_finished, 40)
    c.rec(**res)
    await asyncio.sleep(1.5)
    return res


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int); ap.add_argument("out"); ap.add_argument("duration", type=float)
    ap.add_argument("--pattern", default="qa")
    ap.add_argument("--delegation", default="disabled")
    ap.add_argument("--count", type=int, default=0, help="stop after N scenarios (0 = duration only)")
    ap.add_argument("--qs", default="q1,q2,q3")
    a = ap.parse_args()
    QS[:] = a.qs.split(",")
    pattern = a.pattern.split(",")
    log = open(a.out, "w")
    uri = f"ws://127.0.0.1:{a.port}/api/conversation"
    async with websockets.connect(uri, origin=f"http://127.0.0.1:{a.port}", max_size=None, ping_interval=None) as ws:
        c = Client(ws, log)
        await ws.send(json.dumps(dict(type="start", chunk_ms=400, delegation_mode=a.delegation)))
        tasks = [asyncio.create_task(c.reader())]
        # wait for ready before pacing
        t_start = time.monotonic()
        await asyncio.sleep(0.5)
        tasks += [asyncio.create_task(c.sender()), asyncio.create_task(c.player())]
        end = t_start + a.duration
        i = 0
        try:
            while time.monotonic() < end and (not a.count or i < a.count):
                kind = pattern[i % len(pattern)]
                lang = "zh" if i % 2 == 0 else "en"
                await scenario(c, kind, lang, i // 2)
                i += 1
                for t in tasks:
                    if t.done() and t.exception():
                        raise t.exception()
        except Exception as e:
            c.rec(ev="client_exception", err=repr(e))
            raise
        finally:
            c.stop = True
            lat = np.array(c.chunk_lat) if c.chunk_lat else np.zeros(1)
            c.rec(ev="summary", scenarios=i, chunks=len(c.chunk_lat), p50=float(np.percentile(lat, 50)),
                  p95=float(np.percentile(lat, 95)), p99=float(np.percentile(lat, 99)), max=float(lat.max()),
                  miss400=float((lat > 400).mean()), elapsed=time.monotonic() - t_start)
            for t in tasks:
                t.cancel()
            await ws.send(json.dumps(dict(type="stop"))) if not ws.close_code else None


asyncio.run(main())
