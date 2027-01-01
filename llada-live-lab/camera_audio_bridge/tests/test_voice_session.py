import asyncio
import types

import numpy as np

from camera_audio_bridge.camera_microphone_provider import MicEvent
from camera_audio_bridge.camera_voice_session import CameraVoiceSession
from camera_audio_bridge.llada_audio_client import LladaStats
from camera_audio_bridge.session_state import State


class FakeLlada:
    def __init__(self):
        self.stats, self.closed, self.on_event, self.sent, self.acks = LladaStats(), asyncio.Event(), None, [], []

    async def send_block(self, pcm, kind="real"):
        self.sent.append(kind); self.stats.frames_sent += 1

    async def send_silence(self, kind="synthetic"):
        self.sent.append(kind)

    async def ack_playback(self, sid, ep, n):
        self.acks.append((sid, n))


class FakeMic:
    def stats(self):
        return {"paused": False}


def audio(t=0.0):
    return MicEvent("audio", t, 1, np.zeros(6400, np.float32))


def make():
    s = CameraVoiceSession(FakeMic(), FakeLlada())
    s._loop = asyncio.get_event_loop()
    return s


def test_mic_blocks_discarded_while_playing_and_resuming():
    async def go():
        s = make()
        s.state.to(State.LISTENING); s._on_mic_event(audio()); assert len(s._mic_q) == 1
        for st in (State.RESPONDING, State.PLAYING):
            s.state.to(st)
        s._on_mic_event(audio()); s.state.to(State.RESUMING); s._on_mic_event(audio())
        assert s.v.mic_blocks_discarded_playback == 2 and len(s._mic_q) == 1
    asyncio.run(go())


def test_mic_backlog_bounded():
    async def go():
        s = make(); s.state.to(State.LISTENING)
        for _ in range(5):
            s._on_mic_event(audio())
        assert len(s._mic_q) == 2 and s.v.mic_blocks_dropped_stale == 3
    asyncio.run(go())


def test_stale_audio_and_ack_without_speaker():
    async def go():
        s = make(); s.state.to(State.LISTENING)
        pkt = lambda sid: {"type": "audio_packet", "packet": {"type": "audio", "speech_id": sid, "epoch": 1, "pcm": np.zeros(1920, np.float32)}}
        s._on_llada({"type": "speech_started", "speech_id": "a", "epoch": 1})
        s._on_llada(pkt("a")); s._on_llada(pkt("old"))
        assert s.v.stale_audio_submissions == 1
        s._on_llada({"type": "audio_packet", "packet": {"type": "done"}})
        await asyncio.sleep(0.2)
        assert s.llada.acks == [("a", 1920)] and s.state.state == State.LISTENING and s.v.replies == 1
        s._on_llada(pkt("a"))        # after the reply ended, stragglers are stale
        assert s.v.stale_audio_submissions == 2
    asyncio.run(go())
