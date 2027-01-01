"""Asyncio WebSocket client for the LLaDA3.0-Live web runtime (loopback only).

Protocol (from repo/hf/serve_web.py): JSON `start{chunk_ms:400}`, then one binary frame per 400 ms: 6400 little-endian
float32 samples at 16 kHz (`b"\\0"` = one all-zero frame). The server answers with `accepted`, `chunk` (model state),
`text`, `audio_packet` (24 kHz float32, base64), `cancel_audio`, `speech_finished`, `error`. The server bounds
un-acknowledged audio to 400 ms via `playback` acks; see CameraVoiceSession for how acks are derived.
"""
from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

import numpy as np
import websockets

BLOCK_SAMPLES = 6400


@dataclass
class LladaStats:
    frames_sent: int = 0
    real_frames: int = 0
    synthetic_frames: int = 0
    injected_frames: int = 0
    chunks: int = 0
    errors: list = field(default_factory=list)
    latencies_ms: list = field(default_factory=list)
    states: dict = field(default_factory=dict)
    speeches: int = 0
    audio_packets: int = 0
    cancels: int = 0
    texts: list = field(default_factory=list)


class LladaAudioClient:
    def __init__(self, port: int = 18884, *, delegation_mode: str = "disabled", on_event: Callable[[dict], None] | None = None):
        self.uri = f"ws://127.0.0.1:{port}/api/conversation"
        self.origin = f"http://127.0.0.1:{port}"
        self.delegation_mode = delegation_mode
        self.on_event = on_event or (lambda e: None)
        self.ws = None
        self.ready: dict = {}
        self.stats = LladaStats()
        self._reader: asyncio.Task | None = None
        self.closed = asyncio.Event()

    async def connect(self, timeout: float = 120.0) -> dict:
        self.ws = await websockets.connect(self.uri, origin=self.origin, max_size=None, ping_interval=None,
                                           open_timeout=30)
        await self.ws.send(json.dumps(dict(type="start", chunk_ms=400, delegation_mode=self.delegation_mode)))
        first = json.loads(await asyncio.wait_for(self.ws.recv(), timeout))
        if first.get("type") != "ready":
            raise RuntimeError(f"unexpected first message: {first.get('type')}")
        self.ready = first
        self._reader = asyncio.create_task(self._read())
        return first

    async def send_block(self, pcm16k: np.ndarray, *, kind: str = "real") -> None:
        a = np.asarray(pcm16k, dtype="<f4")
        if a.shape != (BLOCK_SAMPLES,):
            raise ValueError(f"expected {BLOCK_SAMPLES} samples, got {a.shape}")
        await self.ws.send(a.tobytes())
        self._count(kind)

    async def send_silence(self, *, kind: str = "synthetic") -> None:
        """One explicit all-zero 400 ms frame (`b"\\0"`). Callers must label it: it is not a recording."""
        await self.ws.send(b"\0")
        self._count(kind)

    def _count(self, kind: str) -> None:
        s = self.stats
        s.frames_sent += 1
        if kind == "real":
            s.real_frames += 1
        elif kind == "injected":
            s.injected_frames += 1
        else:
            s.synthetic_frames += 1

    async def send_json(self, **msg) -> None:
        await self.ws.send(json.dumps(msg))

    async def ack_playback(self, speech_id: str, epoch: int, samples: int) -> None:
        await self.send_json(type="playback", speech_id=speech_id, epoch=epoch, played_samples=int(samples))

    async def interrupt(self) -> None:
        await self.send_json(type="interrupt")

    async def _read(self) -> None:
        s = self.stats
        try:
            async for raw in self.ws:
                now = time.monotonic()
                d = json.loads(raw)
                k = d.get("type")
                if k == "chunk":
                    s.chunks += 1
                    s.latencies_ms.append(d["latency_ms"])
                    s.states[d["state"]] = s.states.get(d["state"], 0) + 1
                elif k == "text":
                    s.texts.append(d["text"])
                elif k == "audio_packet":
                    p = d["packet"]
                    if p["type"] == "audio":
                        s.audio_packets += 1
                        p = dict(p, pcm=np.frombuffer(base64.b64decode(p.pop("pcm_f32_base64")), dtype="<f4"))
                    d = dict(d, packet=p)
                elif k == "speech_started":
                    s.speeches += 1
                elif k == "cancel_audio":
                    s.cancels += 1
                elif k in ("error", "call_error"):
                    s.errors.append(d)
                d["_t"] = now
                self.on_event(d)
        except websockets.ConnectionClosed as e:
            self.stats.errors.append({"type": "closed", "code": e.code})
        finally:
            self.closed.set()

    async def close(self) -> None:
        if self.ws is not None and not self.closed.is_set():
            try:
                await self.ws.send(json.dumps(dict(type="stop")))
            except Exception:
                pass
        if self.ws is not None:
            await self.ws.close()
        if self._reader:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)
