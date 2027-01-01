"""Camera native microphone stream -> 400 ms / 6400-sample float32 blocks at 16 kHz for LLaDA.

    MCP start_audio_stream (control, persistent MCP client)
    HTTP GET /audio/stream/{id} (dedicated persistent connection, reader thread)
      -> AStreamParser (records, independent of HTTP chunking)
      -> continuity checks (epoch / seq / flags) -> G.711 decode -> stateful 8->16 kHz -> 400 ms aggregation
      -> bounded event queue -> frames()

Discontinuous audio is never joined: any epoch change, planned pause, sequence gap or reconnect resets the resampler
and discards the partial block. Nothing is written to disk. Only a stream started by this provider is ever stopped.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import requests

from .audio_codec import StatefulResampler8to16, alaw_to_float16k
from .audio_stream_parser import (AStreamParser, CTL_HELLO, CTL_PAUSED, CTL_RESUMED, FLAG_DISCONTINUITY, FLAG_RESUME,
                                  Record, TYPE_CONTROL, TYPE_DATA)
from .camera_mcp_client import CameraMCPClient, CameraMCPError

BLOCK_SAMPLES = 6400          # 400 ms @ 16 kHz
FRAME_MS = 40


class StreamConflict(RuntimeError):
    """A stream or capture/playback owned by someone else is active; we never take it over."""


@dataclass
class MicEvent:
    kind: str                  # audio | paused | resumed | epoch | gap | drop | reconnected | eof | error
    t: float                   # host monotonic time
    epoch: int = 0
    pcm: np.ndarray | None = field(default=None, repr=False)
    data: dict = field(default_factory=dict)


class CameraMicrophoneProvider:
    def __init__(self, client: CameraMCPClient, *, base_url: str | None = None, max_duration_s: int = 3600,
                 connect_timeout_s: int = 30, playback_policy: str = "auto_pause", read_timeout_s: float = 10.0,
                 queue_blocks: int = 20, auto_reconnect: bool = True, max_reconnects: int = 5,
                 session_factory=requests.Session):
        self.client = client
        self.base_url = (base_url or client.base_url).rstrip("/")
        self.max_duration_s, self.connect_timeout_s, self.policy = max_duration_s, connect_timeout_s, playback_policy
        self.read_timeout_s = read_timeout_s
        self.auto_reconnect, self.max_reconnects = auto_reconnect, max_reconnects
        self._session_factory = session_factory
        self._q: queue.Queue[MicEvent] = queue.Queue(maxsize=queue_blocks)
        self._ctl_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._resp = None
        self._stream_id: str | None = None
        self._url: str | None = None
        self._owned = False
        self._lock = threading.Lock()
        self._reset_counters()

    # ------------------------------------------------------------------ counters
    def _reset_counters(self) -> None:
        self.c = dict(records=0, data_frames=0, blocks=0, blocks_dropped_overflow=0, unexplained_gap_frames=0,
                      planned_gap_frames=0, epoch_changes=0, paused_markers=0, resumed_markers=0, unknown_control=0,
                      partial_discarded_ms=0.0, http_drops=0, read_timeouts=0, reconnects=0, reconnect_failures=0,
                      bytes=0, resync_bytes=0, bad_headers=0, real_audio_ms=0.0, duplicate_or_regress=0)
        self.resume_log: list[dict] = []      # per resume: host times of RESUMED marker and first valid frame
        self._parser = AStreamParser()
        self._rs = StatefulResampler8to16()
        self._agg: list[np.ndarray] = []
        self._agg_n = 0
        self._epoch: int | None = None
        self._last_seq: int | None = None
        self._paused = False
        self._paused_since: float | None = None
        self._paused_wall = 0.0
        self._t_start: float | None = None
        self._pending_resume: dict | None = None
        self._after_gap = False
        self._first_seq_block: tuple[int, int] | None = None
        self.hello: dict = {}

    # ------------------------------------------------------------------ control plane
    def _tool(self, name, args=None, retries=None):
        with self._ctl_lock:
            return self.client.call_tool(name, args, retries=retries)

    def get_status(self) -> dict:
        """Camera-side stream status (MCP get_audio_stream_status)."""
        return self._tool("get_audio_stream_status")

    @property
    def stream_id(self) -> str | None:
        return self._stream_id

    def start(self) -> dict:
        st = self.get_status()
        if st.get("stream_active"):
            raise StreamConflict(f"a native stream is already active (id hash {hash_id(st.get('stream_id'))}); "
                                 "not taking over a stream this provider did not start")
        a = self._tool("get_audio_status")
        if str(a.get("service_state", "")).upper() not in ("IDLE", ""):
            raise StreamConflict(f"camera audio busy: {a.get('service_state')}")
        self._reset_counters()
        self._stop.clear()
        r = self._tool("start_audio_stream", {"max_duration_s": self.max_duration_s,
                                              "connect_timeout_s": self.connect_timeout_s,
                                              "playback_policy": self.policy}, retries=0)
        self._stream_id, self._url, self._owned = r["stream_id"], r["audio_stream_url"], True
        self._t_start = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True, name="mic-reader")
        self._thread.start()
        return r

    def stop(self) -> None:
        """Stop only the stream this provider started; release the GET connection and reader thread."""
        self._stop.set()
        self._close_resp()
        if self._thread:
            self._thread.join(10)
        if self._owned:
            try:
                st = self.get_status()
                if st.get("stream_id") == self._stream_id and st.get("stream_active"):
                    self._tool("stop_audio_stream")
            except CameraMCPError:
                pass
            self._owned = False
        self._put(MicEvent("eof", time.monotonic()))

    def reconnect(self) -> bool:
        """Drop the GET connection and re-attach to our still-active stream (reader loop re-opens it)."""
        self._close_resp()
        return True

    # ------------------------------------------------------------------ data plane
    def _close_resp(self) -> None:
        r, self._resp = self._resp, None
        if r is not None:
            try:
                r.close()
            except Exception:
                pass

    def _put(self, ev: MicEvent) -> None:
        try:
            self._q.put_nowait(ev)
        except queue.Full:
            try:                         # bounded: drop the oldest, never block the reader
                old = self._q.get_nowait()
                if old.kind == "audio":
                    self.c["blocks_dropped_overflow"] += 1
                    self._after_gap = True
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(ev)
            except queue.Full:
                pass

    def frames(self, timeout: float | None = None) -> Iterator[MicEvent]:
        """Blocking iterator over events until stop(); yields audio blocks and markers in order."""
        while True:
            try:
                ev = self._q.get(timeout=timeout if timeout is not None else 0.5)
            except queue.Empty:
                if self._stop.is_set() and self._q.empty():
                    return
                if timeout is not None:
                    return
                continue
            yield ev
            if ev.kind == "eof":
                return

    def _run(self) -> None:
        attempts = 0
        while not self._stop.is_set():
            reason = self._stream_once()
            if self._stop.is_set():
                break
            self.c["http_drops"] += 1
            self._reset_signal("reconnect")
            self._put(MicEvent("drop", time.monotonic(), data={"reason": reason}))
            if not self.auto_reconnect or attempts >= self.max_reconnects:
                self._put(MicEvent("error", time.monotonic(), data={"reason": f"stream lost: {reason}"}))
                break
            attempts += 1
            time.sleep(min(0.2 * attempts, 1.0))
            try:
                st = self.get_status()
            except CameraMCPError:
                self.c["reconnect_failures"] += 1
                continue
            if not st.get("stream_active") or st.get("stream_id") != self._stream_id:
                self._put(MicEvent("error", time.monotonic(), data={"reason": "stream ended on camera: " + str(st.get("end_reason"))}))
                break
            self.c["reconnects"] += 1
        self._put(MicEvent("eof", time.monotonic()))

    def _stream_once(self) -> str:
        s = self._session_factory()
        try:
            self._resp = s.get(self._url, headers=self.client.auth_headers(), stream=True,
                               timeout=(self.client.connect_timeout_s, self.read_timeout_s))
            if self._resp.status_code != 200:
                return f"http {self._resp.status_code}"
            self._parser = AStreamParser()
            for chunk in self._resp.iter_content(chunk_size=None):
                if self._stop.is_set():
                    return "stopped"
                self.c["bytes"] += len(chunk)
                for rec in self._parser.feed(chunk):
                    self._on_record(rec)
                self.c["resync_bytes"] = self._parser.resync_bytes
                self.c["bad_headers"] = self._parser.bad_headers
            return "eof"
        except requests.exceptions.ReadTimeout:
            self.c["read_timeouts"] += 1
            return "read_timeout"
        except (requests.RequestException, OSError, AttributeError) as e:
            return type(e).__name__
        finally:
            self._close_resp()
            s.close()

    # ------------------------------------------------------------------ record handling
    def _discard_partial(self) -> None:
        self.c["partial_discarded_ms"] += self._agg_n / 16.0
        self._agg.clear()
        self._agg_n = 0

    def _reset_signal(self, why: str) -> None:
        self._discard_partial()
        self._rs.reset()
        self._last_seq = None
        self._after_gap = True

    def _on_record(self, r: Record) -> None:
        now = time.monotonic()
        self.c["records"] += 1
        if r.type == TYPE_CONTROL:
            k = r.control_kind
            if k == CTL_HELLO:
                self.hello = {"epoch": r.epoch, "rate": int.from_bytes(r.payload[4:6], "little"),
                              "frame_bytes": int.from_bytes(r.payload[6:8], "little")}
            elif k == CTL_PAUSED:
                self.c["paused_markers"] += 1
                self._paused, self._paused_since = True, now
                self._reset_signal("paused")
                self._put(MicEvent("paused", now, r.epoch))
            elif k == CTL_RESUMED:
                self.c["resumed_markers"] += 1
                info = r.resumed_info()
                self.c["planned_gap_frames"] += info.get("gap_frames", 0)
                self._pending_resume = {"t_resumed_marker": now, "epoch": r.epoch, **info}
                self._put(MicEvent("resumed", now, r.epoch, data=info))
            else:
                self.c["unknown_control"] += 1
            return
        if r.type != TYPE_DATA or len(r.payload) == 0:
            self.c["unknown_control"] += 1
            return
        self.c["data_frames"] += 1
        first_after_reset = self._last_seq is None
        if self._epoch is not None and r.epoch != self._epoch:
            self.c["epoch_changes"] += 1
            self._reset_signal("epoch")
            first_after_reset = True
            self._put(MicEvent("epoch", now, r.epoch, data={"from": self._epoch}))
        elif self._last_seq is not None:
            if r.seq <= self._last_seq:
                self.c["duplicate_or_regress"] += 1
                return
            if r.seq != self._last_seq + 1:
                lost = r.seq - self._last_seq - 1
                if r.flags & FLAG_DISCONTINUITY:
                    self.c["planned_gap_frames"] += 0
                else:
                    self.c["unexplained_gap_frames"] += lost
                self._reset_signal("gap")
                first_after_reset = True
                self._put(MicEvent("gap", now, r.epoch, data={"lost_frames": lost, "flagged": bool(r.flags & FLAG_DISCONTINUITY)}))
        self._epoch, self._last_seq = r.epoch, r.seq
        if r.flags & (FLAG_RESUME | FLAG_DISCONTINUITY) and not first_after_reset:
            self._reset_signal("flagged")
        if self._paused:
            self._paused = False
            if self._paused_since is not None:
                self._paused_wall += now - self._paused_since
            self._paused_since = None
        if self._pending_resume is not None:
            self._pending_resume["t_first_frame"] = now
            self._pending_resume["first_frame_after_marker_ms"] = (now - self._pending_resume["t_resumed_marker"]) * 1000
            self.resume_log.append(self._pending_resume)
            self._pending_resume = None
        if self._agg_n == 0:
            self._first_seq_block = (r.seq, r.mono_ms)
        y = alaw_to_float16k(self._rs, r.payload)
        self._agg.append(y)
        self._agg_n += len(y)
        self.c["real_audio_ms"] += FRAME_MS
        while self._agg_n >= BLOCK_SAMPLES:
            allp = np.concatenate(self._agg)
            blk, rest = allp[:BLOCK_SAMPLES].copy(), allp[BLOCK_SAMPLES:]
            self._agg, self._agg_n = ([rest], len(rest)) if len(rest) else ([], 0)
            self.c["blocks"] += 1
            first = self._first_seq_block
            self._first_seq_block = (r.seq, r.mono_ms) if len(rest) else None
            self._put(MicEvent("audio", now, r.epoch, blk, {"seq_first": first[0] if first else None,
                                                            "after_gap": self._after_gap}))
            self._after_gap = False

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict:
        now = time.monotonic()
        wall = (now - self._t_start) if self._t_start else 0.0
        paused = self._paused_wall + ((now - self._paused_since) if self._paused_since else 0.0)
        listening = max(1e-9, wall - paused)
        seen = self.c["data_frames"]
        return {**self.c, "stream_id_hash": hash_id(self._stream_id), "epoch": self._epoch, "last_seq": self._last_seq,
                "paused": self._paused, "wall_s": round(wall, 2), "paused_wall_s": round(paused, 2),
                "listening_coverage": round(min(1.0, self.c["real_audio_ms"] / 1000 / listening), 5),
                "contiguity": round(seen / max(1, seen + self.c["unexplained_gap_frames"]), 6),
                "queue_depth": self._q.qsize(), "hello": self.hello}


def hash_id(sid: str | None) -> str | None:
    import hashlib
    return hashlib.sha256(sid.encode()).hexdigest()[:8] if sid else None
