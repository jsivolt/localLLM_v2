"""Camera speaker provider: upload -> play -> confirm completion from the camera's own audio state machine.

`play_audio` returning OK only means playback *started*. Completion is declared only when get_audio_status shows
the playback state back at idle AND the playback counters advanced (completed/stopped/failed) for this clip.
The camera itself infers the end from the clip duration (capabilities.playback.completion), so this proves the
camera finished feeding the speaker, not that sound was heard; that needs an external recorder or a listener.

The provider never changes the camera volume.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from .audio_codec import MAX_CLIP_BYTES, MAX_CLIP_MS, validate_clip
from .camera_mcp_client import CameraMCPClient, CameraMCPError


class PlaybackError(RuntimeError):
    pass


class PlaybackTimeout(PlaybackError):
    pass


@dataclass
class AudioStatus:
    raw: dict
    service_state: str
    playback_state: str
    started: int
    completed: int
    stopped: int
    failed: int
    clips_count: int
    clips_reserved: int
    volume_percent: int | None
    last_error: object
    stream_active: bool | None = None

    @classmethod
    def parse(cls, d: dict) -> "AudioStatus":
        pc = d.get("playback_counters") or {}
        clips = d.get("clips") or {}
        vol = d.get("volume") or {}
        return cls(raw=d, service_state=str(d.get("service_state", "")), playback_state=str(d.get("playback_state", "")),
                   started=int(pc.get("started", 0)), completed=int(pc.get("completed", 0)),
                   stopped=int(pc.get("stopped", 0)), failed=int(pc.get("failed", 0)),
                   clips_count=int(clips.get("count", 0)), clips_reserved=int(clips.get("reserved", 0)),
                   volume_percent=vol.get("percent"), last_error=d.get("last_error"))

    @property
    def playing(self) -> bool:
        return self.playback_state.lower() not in ("idle", "") or self.service_state.upper() == "PLAYING"


@dataclass
class ClipInfo:
    clip_id: str
    duration_ms: float
    size_bytes: int
    upload_ms: float
    uploaded_at: float


@dataclass
class PlaybackResult:
    clip_id: str
    ok: bool
    outcome: str                 # completed | stopped | failed | timeout
    play_request_ms: float
    wait_ms: float               # from play_audio return to confirmed completion
    expected_ms: float
    completion_overhead_ms: float  # wait_ms - expected_ms (detection latency + camera tail)
    polls: int
    helper: dict = field(default_factory=dict)


class CameraSpeakerProvider:
    def __init__(self, client: CameraMCPClient, *, max_clip_ms: int = MAX_CLIP_MS, max_clip_bytes: int = MAX_CLIP_BYTES,
                 clip_ttl_s: float = 60.0, poll_interval_s: float = 0.05, completion_margin_s: float = 3.0,
                 clock: Callable[[], float] = time.perf_counter, sleep: Callable[[float], None] = time.sleep):
        self.client = client
        self.max_clip_ms, self.max_clip_bytes = max_clip_ms, max_clip_bytes
        self.clip_ttl_s = clip_ttl_s
        self.poll_interval_s = poll_interval_s
        self.completion_margin_s = completion_margin_s
        self.clock, self.sleep = clock, sleep
        self._baseline: dict[str, AudioStatus] = {}
        self.clips: dict[str, ClipInfo] = {}

    # -- status / capabilities ------------------------------------------------
    def get_status(self) -> AudioStatus:
        return AudioStatus.parse(self.client.call_tool("get_audio_status"))

    def get_volume(self) -> int:
        return int(self.client.call_tool("get_volume")["volume_percent"])

    # -- upload ---------------------------------------------------------------
    def upload_audio(self, alaw: bytes) -> ClipInfo:
        dur = validate_clip(alaw, self.max_clip_ms, self.max_clip_bytes)
        t0 = self.clock()
        info = self.client.upload(alaw)
        ms = (self.clock() - t0) * 1000
        if info.get("codec") != "g711a" or info.get("sample_rate") != 8000 or info.get("channels") != 1:
            raise PlaybackError(f"camera reports unexpected format: {info}")
        if abs(float(info.get("duration_ms", -1)) - dur) > 1.0 or int(info.get("size_bytes", -1)) != len(alaw):
            raise PlaybackError(f"camera clip length mismatch: sent {len(alaw)} B/{dur:.0f} ms, got {info}")
        clip = ClipInfo(info["clip_id"], dur, len(alaw), ms, self.clock())
        self.clips[clip.clip_id] = clip
        return clip

    def clip_expired(self, clip_id: str, margin_s: float = 2.0) -> bool:
        c = self.clips.get(clip_id)
        return c is None or (self.clock() - c.uploaded_at) > self.clip_ttl_s - margin_s

    # -- playback -------------------------------------------------------------
    def play_audio(self, clip_id: str) -> float:
        """Start playback (non-blocking on the camera). Returns request latency in ms. Not retried: a lost
        reply may still have started playback, so failures are resolved via get_status()."""
        self._baseline[clip_id] = self.get_status()
        t0 = self.clock()
        self.client.call_tool("play_audio", {"clip_id": clip_id}, retries=0)
        return (self.clock() - t0) * 1000

    def wait_playback_complete(self, clip_id: str, expected_ms: float | None = None,
                               timeout_s: float | None = None) -> PlaybackResult:
        base = self._baseline.get(clip_id)
        if base is None:
            base = self.get_status()
        if expected_ms is None:
            expected_ms = self.clips[clip_id].duration_ms if clip_id in self.clips else 0.0
        timeout_s = timeout_s if timeout_s is not None else expected_ms / 1000 + self.completion_margin_s
        t0 = self.clock()
        polls, seen_playing = 0, False
        status_errors = 0
        while True:
            try:
                st = self.get_status()
            except CameraMCPError:          # transient status failure (e.g. 503 during a state transition): keep polling
                status_errors += 1
                if self.clock() - t0 > timeout_s:
                    wait_ms = (self.clock() - t0) * 1000
                    return PlaybackResult(clip_id, False, "timeout", 0.0, wait_ms, expected_ms, wait_ms - expected_ms, polls)
                self.sleep(self.poll_interval_s)
                continue
            polls += 1
            seen_playing |= st.playing
            advanced = (st.completed > base.completed, st.stopped > base.stopped, st.failed > base.failed)
            if not st.playing and any(advanced) and (seen_playing or st.started > base.started):
                outcome = "completed" if advanced[0] else "stopped" if advanced[1] else "failed"
                wait_ms = (self.clock() - t0) * 1000
                helper = st.raw.get("last_playback_helper") or {}
                return PlaybackResult(clip_id, outcome == "completed", outcome, 0.0, wait_ms, expected_ms,
                                      wait_ms - expected_ms, polls, helper)
            if self.clock() - t0 > timeout_s:
                wait_ms = (self.clock() - t0) * 1000
                return PlaybackResult(clip_id, False, "timeout", 0.0, wait_ms, expected_ms, wait_ms - expected_ms, polls)
            self.sleep(self.poll_interval_s)

    def play_and_wait(self, clip_id: str, timeout_s: float | None = None) -> PlaybackResult:
        clip = self.clips.get(clip_id)
        req_ms = self.play_audio(clip_id)
        res = self.wait_playback_complete(clip_id, clip.duration_ms if clip else None, timeout_s)
        res.play_request_ms = req_ms
        if res.outcome == "timeout":
            self.stop_audio()
        return res

    def stop_audio(self) -> float:
        t0 = self.clock()
        self.client.call_tool("stop_audio")
        return (self.clock() - t0) * 1000

    def stop_and_confirm(self, timeout_s: float = 3.0) -> tuple[float, float]:
        """stop_audio, then poll until the camera reports playback idle. Returns (request_ms, until_idle_ms)."""
        t0 = self.clock()
        req = self.stop_audio()
        while self.get_status().playing:
            if self.clock() - t0 > timeout_s:
                raise PlaybackTimeout("playback still active after stop_audio")
            self.sleep(self.poll_interval_s)
        return req, (self.clock() - t0) * 1000

    def speak_alaw(self, alaw: bytes) -> PlaybackResult:
        clip = self.upload_audio(alaw)
        return self.play_and_wait(clip.clip_id)
