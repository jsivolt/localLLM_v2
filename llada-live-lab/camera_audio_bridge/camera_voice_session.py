"""Half-duplex voice session: camera microphone -> LLaDA3.0-Live -> camera speaker (one persistent LLaDA session).

Input pacing: LLaDA generates per received 400 ms input frame, so the sender emits exactly one frame every 400 ms:
  * LISTENING / RESPONDING : the newest real microphone block (or an injected, labelled test block);
  * otherwise / no block    : an explicit synthetic-silence frame (`b"\\0"`), counted separately. Synthetic silence is
                              never counted as real recording coverage and is not full-duplex listening.
Microphone blocks captured while the camera speaker is active or the mic is resuming (PLAYING / RESUMING, including the
inter-clip resume windows of a multi-clip reply and a post-play hold-off) are counted and dropped in memory.

Playback acks (deviation, documented in the report): the LLaDA server only admits audio while <=400 ms is un-acked. The
bridge acks a packet when it is accepted into the bounded SegmentScheduler buffer (blocking when the buffer applies
backpressure). That is a buffer hand-off ack, not audible-playback evidence; audible completion is decided separately
from the camera's real playback counters inside the scheduler/provider.
"""
from __future__ import annotations

import asyncio
import collections
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .camera_microphone_provider import BLOCK_SAMPLES, CameraMicrophoneProvider
from .camera_speaker_provider import CameraSpeakerProvider
from .llada_audio_client import LladaAudioClient
from .segment_scheduler import SegmentScheduler
from .session_state import InvalidTransition, SessionState, State

TICK_S = 0.4


@dataclass
class VoiceStats:
    mic_blocks_sent: int = 0
    mic_blocks_discarded_playback: int = 0
    mic_blocks_dropped_stale: int = 0
    synthetic_silence_frames: int = 0
    injected_frames: int = 0
    replies: int = 0
    clips_played: int = 0
    clip_failures: int = 0
    stale_audio_submissions: int = 0
    cancels: int = 0
    tick_late_ms: list = field(default_factory=list)
    mic_events: list = field(default_factory=list)
    reply_log: list = field(default_factory=list)     # per reply timing record
    errors: list = field(default_factory=list)


class CameraVoiceSession:
    def __init__(self, mic: CameraMicrophoneProvider, llada: LladaAudioClient, *, uploader: CameraSpeakerProvider | None = None,
                 player: CameraSpeakerProvider | None = None, aggregation_ms: int = 1600, hold_off_ms: int = 800,
                 max_mic_backlog: int = 2):
        self.mic, self.llada = mic, llada
        self.up, self.pl = uploader, player
        self.speaker = uploader is not None and player is not None
        self.aggregation_ms, self.hold_off_s = aggregation_ms, hold_off_ms / 1000
        self.max_mic_backlog = max_mic_backlog
        self.state = SessionState()
        self.v = VoiceStats()
        self._mic_q: collections.deque = collections.deque()
        self._inject_q: collections.deque = collections.deque()
        self._stop = asyncio.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._speech: dict | None = None     # current reply: id, scheduler, worker queue, samples acked, timing
        self._reply_drained_t: float | None = None
        self._last_inject_t: float | None = None
        self.llada.on_event = self._on_llada

    # ------------------------------------------------------------------ helpers
    def _to(self, st: State, why: str) -> None:
        try:
            self.state.to(st, why)
        except InvalidTransition as e:
            self.v.errors.append(f"transition: {e}")

    def inject(self, pcm16k: np.ndarray) -> int:
        """Queue labelled SYNTHETIC-INJECTED test speech (not a human microphone test). Returns block count."""
        pcm = np.pad(np.asarray(pcm16k, dtype=np.float32), (0, (-len(pcm16k)) % BLOCK_SAMPLES))
        blocks = pcm.reshape(-1, BLOCK_SAMPLES)
        for b in blocks:
            self._inject_q.append(b.copy())
        return len(blocks)

    @property
    def injection_pending(self) -> bool:
        return bool(self._inject_q)

    # ------------------------------------------------------------------ lifecycle
    async def run(self, duration_s: float) -> None:
        self._loop = asyncio.get_running_loop()
        await self.llada.connect()
        self.mic.start()
        self._to(State.LISTENING, "mic started")
        pump = threading.Thread(target=self._mic_pump, daemon=True, name="mic-pump")
        pump.start()
        t_end = time.monotonic() + duration_s
        try:
            await self._sender(t_end)
        finally:
            await self.shutdown()

    async def shutdown(self) -> None:
        self._to(State.STOPPED, "shutdown") if self.state.state != State.STOPPED else None
        self._stop.set()
        sp, self._speech = self._speech, None
        if sp and sp.get("sched"):
            try:
                await asyncio.get_running_loop().run_in_executor(None, sp["sched"].cancel)
            except Exception as e:
                self.v.errors.append(f"cancel at shutdown: {e}")
        if sp and sp.get("worker"):
            sp["worker"].cancel()
        await self.llada.close()
        await asyncio.get_running_loop().run_in_executor(None, self.mic.stop)

    def request_stop(self) -> None:
        if self._loop:
            self._loop.call_soon_threadsafe(self._stop.set)

    # ------------------------------------------------------------------ microphone side (thread -> loop)
    def _mic_pump(self) -> None:
        for ev in self.mic.frames():
            self._loop.call_soon_threadsafe(self._on_mic_event, ev)
            if ev.kind == "eof":
                return

    def _on_mic_event(self, ev) -> None:
        if ev.kind == "audio":
            if self.state.discard_mic():
                self.v.mic_blocks_discarded_playback += 1
                self._last_mic_discard = ev.t
                return
            self._mic_q.append(ev)
            while len(self._mic_q) > self.max_mic_backlog:
                self._mic_q.popleft()
                self.v.mic_blocks_dropped_stale += 1
            return
        self.v.mic_events.append((round(ev.t, 3), ev.kind, ev.epoch, ev.data))
        if ev.kind == "error":
            self.v.errors.append("mic: " + str(ev.data))
            self._to(State.RECOVERING, "mic error")

    # ------------------------------------------------------------------ sender (strict 400 ms cadence)
    async def _sender(self, t_end: float) -> None:
        nxt = time.monotonic()
        while not self._stop.is_set() and time.monotonic() < t_end and not self.llada.closed.is_set():
            now = time.monotonic()
            self.v.tick_late_ms.append(max(0.0, (now - nxt) * 1000))
            st = self.state.state
            self._maybe_finish_resume(now)
            if st == State.RECOVERING:
                await self._recover()
                nxt = time.monotonic()
                continue
            if st == State.ERROR:
                break
            if self._inject_q and st in (State.LISTENING, State.RESPONDING):
                await self.llada.send_block(self._inject_q.popleft(), kind="injected")
                self.v.injected_frames += 1
                self._last_inject_t = time.monotonic()
                self._mic_q.clear()      # the injected block stands in for this tick; real block is not forwarded
            elif st in (State.LISTENING, State.RESPONDING) and self._mic_q:
                ev = self._mic_q.popleft()
                await self.llada.send_block(ev.pcm, kind="real")
                self.v.mic_blocks_sent += 1
            else:
                await self.llada.send_silence(kind="synthetic")
                self.v.synthetic_silence_frames += 1
            nxt += TICK_S
            await asyncio.sleep(max(0.0, nxt - time.monotonic()))
        if self.llada.stats.errors:
            self.v.errors.extend(str(e) for e in self.llada.stats.errors)

    def _maybe_finish_resume(self, now: float) -> None:
        if self.state.state == State.RESUMING and self._reply_drained_t is not None \
                and now - self._reply_drained_t >= self.hold_off_s and self.mic.stats()["paused"] is False \
                and not (self._speech and self._speech.get("active")):
            self._reply_drained_t = None
            self._mic_q.clear()
            self._to(State.LISTENING, "reply drained, mic resumed, hold-off elapsed")

    async def _recover(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(None, self.mic.stop)
            await loop.run_in_executor(None, self.mic.start)
            self._to(State.LISTENING, "mic stream restarted")
        except Exception as e:                      # StreamConflict etc.: report, do not take over
            self.v.errors.append(f"recover failed: {e!r}")
            self._to(State.ERROR, "recovery failed")

    # ------------------------------------------------------------------ LLaDA events (run on the loop)
    def _on_llada(self, d: dict) -> None:
        k = d.get("type")
        if k == "speech_started":
            self._begin_speech(d)
        elif k == "audio_packet":
            p = d["packet"]
            sp = self._speech
            if p["type"] == "audio":
                if sp is None or p["speech_id"] != sp["id"]:
                    self.v.stale_audio_submissions += 1      # audio of a cancelled / other speech is never submitted
                    return
                sp["q"].put_nowait(p)
            elif p["type"] == "done" and sp is not None:
                sp["q"].put_nowait(None)
        elif k == "cancel_audio":
            self.v.cancels += 1
            asyncio.ensure_future(self._cancel_speech("cancel_audio:" + str(d.get("reason"))))
        elif k == "speech_finished" and self._speech is not None:
            self._speech["q"].put_nowait(None)

    def _begin_speech(self, d: dict) -> None:
        if self._speech is not None:
            asyncio.ensure_future(self._cancel_speech("superseded"))
        sid = d.get("speech_id")
        sp = dict(id=sid, epoch=d.get("epoch"), q=asyncio.Queue(), acked=0, active=True, sched=None, t_started=time.monotonic(),
                  t_inject=self._last_inject_t, t_first_play=None, clips=0, ended=False, samples=0)
        self.v.replies += 1
        self._reply_drained_t = None
        if self.speaker:
            sp["sched"] = SegmentScheduler(self.up, self.pl, aggregation_ms=self.aggregation_ms,
                                           on_event=lambda kind, info, sp=sp: self._loop.call_soon_threadsafe(
                                               self._on_sched, sp, kind, info))
            sp["sched"].start()
        sp["worker"] = asyncio.ensure_future(self._worker(sp))
        self._speech = sp
        self._to(State.RESPONDING, f"speech {sid} started")

    async def _worker(self, sp: dict) -> None:
        """Feed packets to the scheduler in order; ack on buffer acceptance; finish on end-of-speech."""
        loop = asyncio.get_running_loop()
        sched: SegmentScheduler | None = sp["sched"]
        try:
            while True:
                p = await sp["q"].get()
                if p is None:
                    break
                pcm = p["pcm"]
                sp["samples"] += len(pcm)
                if sched is not None:
                    ok = await loop.run_in_executor(None, lambda: sched.push_frame(pcm, timeout=30))
                    if not ok:
                        self.v.errors.append("scheduler refused frame (backpressure timeout)")
                        break
                sp["acked"] += len(pcm)
                await self.llada.ack_playback(sp["id"], p["epoch"], sp["acked"])
            if sched is not None:
                m = await loop.run_in_executor(None, sched.finish)
                sp["metrics"] = m
            sp["ended"] = True
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.v.errors.append(f"worker: {e!r}")
        finally:
            sp["active"] = False
            if self._speech is sp:
                self._speech = None
                self._finish_reply(sp)

    def _finish_reply(self, sp: dict) -> None:
        m = sp.get("metrics")
        self.v.reply_log.append(dict(
            speech_id=str(sp["id"])[-6:], samples=sp["samples"], clips=sp["clips"],
            inject_to_speech_started_s=(sp["t_started"] - sp["t_inject"]) if sp["t_inject"] else None,
            inject_to_first_play_s=(sp["t_first_play"] - sp["t_inject"]) if sp["t_inject"] and sp["t_first_play"] else None,
            failures=getattr(m, "play_failures", None)))
        if self.state.state in (State.PLAYING, State.RESPONDING):
            self._to(State.RESUMING, "reply drained") if self.state.state == State.PLAYING else self._to(State.LISTENING, "reply empty")
        self._reply_drained_t = time.monotonic()

    async def _cancel_speech(self, why: str) -> None:
        sp, self._speech = self._speech, None
        if sp is None:
            return
        sp["active"] = False
        sp["worker"].cancel()
        if sp["sched"] is not None:
            try:
                await asyncio.get_running_loop().run_in_executor(None, sp["sched"].cancel)
            except Exception as e:
                self.v.errors.append(f"cancel: {e!r}")
        self._reply_drained_t = time.monotonic()
        if self.state.state in (State.PLAYING, State.RESPONDING):
            self._to(State.RESUMING if self.state.state == State.PLAYING else State.LISTENING, why)

    # ------------------------------------------------------------------ scheduler events (marshalled onto the loop)
    def _on_sched(self, sp: dict, kind: str, info: dict) -> None:
        if sp is not self._speech and kind != "drained":
            return
        if kind == "play_started":
            sp["clips"] += 1
            if sp["t_first_play"] is None:
                sp["t_first_play"] = time.monotonic()
            self._to(State.PLAYING, "clip playing")
        elif kind == "clip_done":
            if info.get("outcome") == "completed":
                self.v.clips_played += 1
            else:
                self.v.clip_failures += 1
            if self.state.state == State.PLAYING:
                self._to(State.RESUMING, "clip finished, mic resuming")

    def status(self) -> dict:
        ls = self.llada.stats
        return dict(state=self.state.state.value, llada_frames=ls.frames_sent, real=ls.real_frames,
                    synthetic=ls.synthetic_frames, injected=ls.injected_frames, chunks=ls.chunks, ws_errors=len(ls.errors),
                    replies=self.v.replies, discarded=self.v.mic_blocks_discarded_playback)
