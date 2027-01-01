"""Voice session state machine: IDLE -> LISTENING -> RESPONDING -> PLAYING -> RESUMING -> LISTENING (+ RECOVERING/ERROR/STOPPED)."""
from __future__ import annotations

import threading
import time
from enum import Enum


class State(str, Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    RESPONDING = "RESPONDING"
    PLAYING = "PLAYING"
    RESUMING = "RESUMING"
    RECOVERING = "RECOVERING"
    ERROR = "ERROR"
    STOPPED = "STOPPED"


S = State
ALLOWED: dict[State, set[State]] = {
    S.IDLE: {S.LISTENING, S.ERROR, S.STOPPED},
    S.LISTENING: {S.RESPONDING, S.PLAYING, S.RECOVERING, S.ERROR, S.STOPPED},
    S.RESPONDING: {S.PLAYING, S.LISTENING, S.RECOVERING, S.ERROR, S.STOPPED},
    S.PLAYING: {S.RESUMING, S.RESPONDING, S.LISTENING, S.RECOVERING, S.ERROR, S.STOPPED},
    S.RESUMING: {S.LISTENING, S.PLAYING, S.RESPONDING, S.RECOVERING, S.ERROR, S.STOPPED},
    S.RECOVERING: {S.LISTENING, S.ERROR, S.STOPPED},
    S.ERROR: {S.RECOVERING, S.STOPPED},
    S.STOPPED: set(),
}
# Half duplex: while the reply is being spoken or the microphone is coming back, captured audio is not user speech.
DISCARD_MIC = {S.PLAYING, S.RESUMING}


class InvalidTransition(RuntimeError):
    pass


class SessionState:
    def __init__(self):
        self._s = State.IDLE
        self._lock = threading.Lock()
        self.history: list[tuple[float, str, str, str]] = []   # (t, from, to, reason)

    @property
    def state(self) -> State:
        return self._s

    def to(self, new: State, reason: str = "") -> bool:
        with self._lock:
            if new == self._s:
                return False
            if new not in ALLOWED[self._s]:
                raise InvalidTransition(f"{self._s.value} -> {new.value} ({reason})")
            self.history.append((time.monotonic(), self._s.value, new.value, reason))
            self._s = new
            return True

    def discard_mic(self) -> bool:
        return self._s in DISCARD_MIC
