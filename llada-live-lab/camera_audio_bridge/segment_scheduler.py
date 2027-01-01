"""Segmented low-latency playback scheduler (A6.3B).

    Talker 80 ms frames -> bounded frame buffer (backpressure) -> aggregator/uploader thread
      (stateful 24k->8k resample, A-law, cut every `aggregation_ms`, HTTP upload) -> FIFO ready queue
      -> single player thread (play_audio, confirm completion from camera state, next clip)

Camera limits honoured: <=4 cached clips (we keep outstanding uploaded-but-unplayed clips <= max_prefetch),
60 s TTL (clips older than ttl - margin are dropped, never played), <=10 s / 128 KiB per clip, exactly one play_audio
in flight (one player thread, guarded by a lock that cancel() also takes), no set_volume, no stream control.
Only the public MCP/HTTP interface is used.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .audio_codec import SRC_RATE, StatefulResampler24to8, encode_chunk, float_to_int16, alaw_duration_ms
from .camera_mcp_client import CameraMCPError
from .camera_speaker_provider import CameraSpeakerProvider

FRAME_MS = 80
FRAME_SAMPLES = SRC_RATE * FRAME_MS // 1000   # 1920


@dataclass
class ClipMetrics:
    seq: int
    clip_id: str = ""
    dur_ms: float = 0.0
    conv_ms: float = 0.0
    upload_ms: float = 0.0
    play_req_ms: float = 0.0
    t_ready: float = 0.0          # uploaded
    t_play_ok: float = 0.0        # play_audio returned (camera accepted)
    t_done: float = 0.0           # completion confirmed from camera state
    wait_ms: float = 0.0
    completion_overhead_ms: float = 0.0
    gap_ms: float | None = None   # prev expected end -> this play accepted (host clock)
    queue_depth: int = 0
    outcome: str = ""
    helper_cpu_ms: float | None = None
    helper_rss_kb: float | None = None


@dataclass
class SessionMetrics:
    session: int
    aggregation_ms: int
    t_first_frame: float = 0.0
    ttfa_proxy_ms: float | None = None   # first frame pushed -> first play_audio accepted (NOT audible latency)
    clips: list[ClipMetrics] = field(default_factory=list)
    upload_failures: int = 0
    play_failures: int = 0
    dropped_clips: int = 0
    stale_dropped: int = 0
    ttl_dropped: int = 0
    max_queue_depth: int = 0
    max_outstanding: int = 0
    frames_in: int = 0
    frames_refused: int = 0


@dataclass
class _Item:
    session: int
    alaw: bytes
    m: ClipMetrics
    clip_id: str = ""
    t_uploaded: float = 0.0


_END = object()


class SegmentScheduler:
    def __init__(self, uploader: CameraSpeakerProvider, player: CameraSpeakerProvider, *, aggregation_ms: int = 800,
                 max_prefetch: int = 2, max_clips: int = 4, buffer_max_ms: int = 6400, clip_ttl_s: float = 60.0,
                 ttl_margin_s: float = 5.0, play_timeout_margin_s: float = 3.0, on_event=None):
        if not 0 < aggregation_ms <= 10000:
            raise ValueError("aggregation_ms must be in 1..10000")
        if max_prefetch >= max_clips:
            raise ValueError("max_prefetch must be below the camera clip cache size")
        self.up, self.pl = uploader, player
        self._on_event = on_event or (lambda kind, info: None)   # 'play_started' / 'clip_done' / 'drained'
        self.aggregation_ms, self.max_prefetch = aggregation_ms, max_prefetch
        self.clip_ttl_s, self.ttl_margin_s, self.play_timeout_margin_s = clip_ttl_s, ttl_margin_s, play_timeout_margin_s
        self._frames: queue.Queue = queue.Queue(maxsize=max(1, buffer_max_ms // FRAME_MS))
        self._ready: queue.Queue = queue.Queue()
        self._cv = threading.Condition()
        self._play_lock = threading.Lock()
        self._outstanding = 0
        self._session = 0
        self._playing = False
        self.m = SessionMetrics(0, aggregation_ms)
        self._threads: list[threading.Thread] = []
        self._seq = 0
        self._prev_expected_end: float | None = None
        self._started = False

    # ---- lifecycle -----------------------------------------------------------
    def start(self) -> None:
        if self._started:
            return
        self._started = True
        for fn in (self._aggregate_loop, self._play_loop):
            t = threading.Thread(target=fn, daemon=True, name=fn.__name__)
            t.start()
            self._threads.append(t)

    def push_frame(self, pcm24k: np.ndarray, timeout: float | None = None) -> bool:
        """Add one 80 ms frame. Blocks while the bounded buffer is full (backpressure). False = refused."""
        if not self.m.t_first_frame:
            self.m.t_first_frame = time.perf_counter()
        try:
            self._frames.put((self._session, np.asarray(pcm24k, dtype=np.float32)), timeout=timeout)
        except queue.Full:
            self.m.frames_refused += 1
            return False
        self.m.frames_in += 1
        return True

    def finish(self, timeout: float = 120.0) -> SessionMetrics:
        """Flush, wait until everything queued has played, stop threads."""
        self._frames.put((self._session, _END))
        for t in self._threads:
            t.join(timeout)
        return self.m

    def cancel(self) -> float:
        """Session cancellation: invalidate everything queued, stop current playback. Returns stop request ms."""
        with self._play_lock:          # no play_audio can start after this point for the old session
            with self._cv:
                self._session += 1
                self._cv.notify_all()
            playing = self._playing
        self._drain(self._frames, count_stale=False)
        if not playing:
            return 0.0
        for attempt in range(3):           # the camera may answer 503 while a playback transition is in progress
            try:
                return self.pl.stop_audio()
            except CameraMCPError:
                time.sleep(0.1)
        self.m.play_failures += 1
        raise CameraMCPError("stop_audio failed after retries")

    @property
    def session(self) -> int:
        return self._session

    @property
    def queue_depth(self) -> int:
        return self._ready.qsize() + (1 if self._playing else 0)

    # ---- internals -----------------------------------------------------------
    @staticmethod
    def _drain(q: queue.Queue, count_stale: bool) -> int:
        n = 0
        try:
            while True:
                q.get_nowait()
                n += 1
        except queue.Empty:
            pass
        return n

    def _release(self) -> None:
        with self._cv:
            self._outstanding = max(0, self._outstanding - 1)
            self._cv.notify_all()

    def _emit(self, session: int, buf: bytearray, conv_ms: float) -> None:
        alaw = bytes(buf)
        self._seq += 1
        m = ClipMetrics(self._seq, dur_ms=alaw_duration_ms(len(alaw)), conv_ms=conv_ms)
        with self._cv:   # backpressure: wait for prefetch slot
            while self._outstanding >= self.max_prefetch and session == self._session:
                self._cv.wait(0.05)
            if session != self._session:
                self.m.stale_dropped += 1
                return
            self._outstanding += 1
            self.m.max_outstanding = max(self.m.max_outstanding, self._outstanding)
        try:
            ci = self.up.upload_audio(alaw)
        except Exception:
            self.m.upload_failures += 1
            self.m.dropped_clips += 1
            self._release()
            return
        m.clip_id, m.upload_ms = ci.clip_id, ci.upload_ms
        m.t_ready = time.perf_counter()
        self.m.clips.append(m)
        self._ready.put(_Item(session, alaw, m, ci.clip_id, m.t_ready))

    def _aggregate_loop(self) -> None:
        rs = StatefulResampler24to8()
        buf, conv_ms, cur = bytearray(), 0.0, self._session
        target = int(self.aggregation_ms * 8)     # A-law bytes at 8 kB/s
        while True:
            session, frame = self._frames.get()
            if session != self._session:          # stale frame from a cancelled session
                self.m.stale_dropped += 1
                continue
            if session != cur:
                rs, buf, conv_ms, cur = StatefulResampler24to8(), bytearray(), 0.0, session
            final = frame is _END
            t0 = time.perf_counter()
            if not final:
                buf += encode_chunk(rs, frame)
            else:
                buf += encode_chunk(rs, np.zeros(0, dtype=np.float32), final=True)
            conv_ms += (time.perf_counter() - t0) * 1000
            while len(buf) >= target and (not final or len(buf) > target):
                self._emit(session, buf[:target], conv_ms); conv_ms = 0.0
                del buf[:target]
            if final:
                if buf:
                    self._emit(session, buf, conv_ms)
                self._ready.put(_END)
                return

    def _play_loop(self) -> None:
        while True:
            item = self._ready.get()
            if item is _END:
                self._on_event("drained", {"t": time.perf_counter()})
                return
            m = item.m
            if item.session != self._session:
                self.m.stale_dropped += 1; self.m.dropped_clips += 1; m.outcome = "stale"; self._release(); continue
            if time.perf_counter() - item.t_uploaded > self.clip_ttl_s - self.ttl_margin_s:
                self.m.ttl_dropped += 1; self.m.dropped_clips += 1; m.outcome = "ttl"; self._release(); continue
            m.queue_depth = self._ready.qsize() + 1
            self.m.max_queue_depth = max(self.m.max_queue_depth, m.queue_depth)
            with self._play_lock:                 # cancel() takes the same lock: no play after cancellation
                if item.session != self._session:
                    self.m.stale_dropped += 1; self.m.dropped_clips += 1; m.outcome = "stale"; self._release(); continue
                try:
                    m.play_req_ms = self.pl.play_audio(item.clip_id)
                except CameraMCPError:
                    try:                           # a lost reply may still have started playback
                        st = self.pl.get_status()
                    except CameraMCPError:
                        st = None
                    base = self.pl._baseline.get(item.clip_id)
                    if st is None or not (base and st.started > base.started):
                        self.m.play_failures += 1; self.m.dropped_clips += 1; m.outcome = "play_failed"; self._release(); continue
                self._playing = True
                m.t_play_ok = time.perf_counter()
            self._on_event("play_started", {"seq": m.seq, "t": m.t_play_ok})
            if self._prev_expected_end is not None:
                m.gap_ms = (m.t_play_ok - self._prev_expected_end) * 1000
            self._prev_expected_end = m.t_play_ok + m.dur_ms / 1000
            if self.m.ttfa_proxy_ms is None and self.m.t_first_frame:
                self.m.ttfa_proxy_ms = (m.t_play_ok - self.m.t_first_frame) * 1000
            r = self.pl.wait_playback_complete(item.clip_id, m.dur_ms, m.dur_ms / 1000 + self.play_timeout_margin_s)
            self._playing = False
            m.t_done, m.wait_ms, m.completion_overhead_ms, m.outcome = time.perf_counter(), r.wait_ms, r.completion_overhead_ms, r.outcome
            h = r.helper or {}
            m.helper_cpu_ms, m.helper_rss_kb = h.get("cpu_ms"), h.get("maxrss_kb")
            if r.outcome == "timeout":
                try:
                    self.pl.stop_audio()
                except CameraMCPError:
                    pass
                self.m.play_failures += 1; self.m.dropped_clips += 1
            elif r.outcome == "failed":
                self.m.play_failures += 1
            self._on_event("clip_done", {"seq": m.seq, "outcome": r.outcome, "t": m.t_done})
            self._release()
