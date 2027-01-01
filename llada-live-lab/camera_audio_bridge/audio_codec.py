"""LLaDA Talker 24 kHz PCM -> camera format (8 kHz mono G.711 A-law).

The resampler is stateful (FIR low-pass with carried filter state and decimation
phase), so feeding a stream in arbitrary chunks gives exactly the same samples as
feeding it in one piece: no clicks at chunk boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import firwin, lfilter

SRC_RATE = 24000
DST_RATE = 8000
DECIM = SRC_RATE // DST_RATE
MAX_CLIP_BYTES = 128 * 1024
MAX_CLIP_MS = 10_000


class AudioFormatError(ValueError):
    pass


class StatefulResampler24to8:
    """Linear-phase FIR low-pass (3.4 kHz) + /3 decimation with carried state.

    The filter's constant group delay is removed: the first `delay` output
    samples are dropped and `flush()` feeds the same number of zeros so the
    output length is ceil(len(input) / 3).
    """

    def __init__(self, numtaps: int = 161, cutoff_hz: float = 3600.0):
        if numtaps % 2 == 0:
            raise ValueError("numtaps must be odd")
        self.taps = firwin(numtaps, cutoff_hz, fs=SRC_RATE, window=("kaiser", 7.0))
        self.delay = numtaps // 2
        self.reset()

    def reset(self) -> None:
        self._zi = np.zeros(len(self.taps) - 1)
        self._skip = self.delay      # filtered samples still to drop (group delay)
        self._phase = 0              # position inside the /3 decimation cycle
        self.in_samples = 0
        self.out_samples = 0

    def _run(self, x: np.ndarray) -> np.ndarray:
        y, self._zi = lfilter(self.taps, 1.0, x, zi=self._zi)
        if self._skip:
            d = min(self._skip, len(y))
            y, self._skip = y[d:], self._skip - d
        out = y[(-self._phase) % DECIM :: DECIM]
        self._phase = (self._phase + len(y)) % DECIM
        self.out_samples += len(out)
        return out

    def process(self, pcm: np.ndarray) -> np.ndarray:
        x = np.asarray(pcm, dtype=np.float64).reshape(-1)
        if not np.isfinite(x).all():
            raise AudioFormatError("non-finite samples")
        self.in_samples += len(x)
        return self._run(x) if len(x) else np.zeros(0)

    def flush(self) -> np.ndarray:
        """Emit the filter tail (call once at the end of an utterance)."""
        return self._run(np.zeros(self.delay))


def float_to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.asarray(x) * 32767.0), -32768, 32767).astype("<i2")


def alaw_encode(pcm16: np.ndarray) -> bytes:
    """ITU-T G.711 A-law, vectorized (matches audioop.lin2alaw for all 65536 inputs)."""
    s = np.asarray(pcm16, dtype=np.int32).reshape(-1)
    neg = s < 0
    a = np.where(neg, -s - 1, s) >> 3          # 13-bit magnitude
    a = np.minimum(a, 4095)
    bitlen = np.floor(np.log2(np.maximum(a, 1))).astype(np.int32) + 1
    exp = np.where(a < 32, 0, bitlen - 5)
    mant = np.where(exp == 0, a >> 1, (a >> exp) & 0x0F)
    code = (exp << 4) | mant
    return (code ^ np.where(neg, 0x55, 0xD5)).astype(np.uint8).tobytes()


def alaw_decode(data: bytes) -> np.ndarray:
    c = np.frombuffer(data, dtype=np.uint8).astype(np.int32) ^ 0x55
    exp = (c >> 4) & 7
    mant = c & 0x0F
    mag = np.where(exp == 0, (mant << 4) + 8, ((mant << 4) + 0x108) << np.maximum(exp - 1, 0))
    return np.where(c & 0x80, mag, -mag).astype("<i2")


@dataclass
class Clip:
    alaw: bytes
    duration_ms: float
    peak: float        # 0..1 of full scale
    rms: float


def alaw_duration_ms(n_bytes: int) -> float:
    return n_bytes * 1000.0 / DST_RATE


def validate_clip(alaw: bytes, max_ms: int = MAX_CLIP_MS, max_bytes: int = MAX_CLIP_BYTES) -> float:
    """Raise AudioFormatError unless the clip fits the camera limits; return duration in ms."""
    if not alaw:
        raise AudioFormatError("empty clip")
    if len(alaw) > max_bytes:
        raise AudioFormatError(f"clip {len(alaw)} B exceeds {max_bytes} B")
    dur = alaw_duration_ms(len(alaw))
    if dur > max_ms:
        raise AudioFormatError(f"clip {dur:.0f} ms exceeds {max_ms} ms")
    return dur


def encode_chunk(resampler: StatefulResampler24to8, pcm24k: np.ndarray, *, final: bool = False) -> bytes:
    """Convert one chunk of 24 kHz mono float/int16 PCM; `final=True` flushes the filter tail."""
    x = np.asarray(pcm24k)
    if x.ndim != 1:
        if x.ndim == 2 and x.shape[1] == 1:
            x = x[:, 0]
        else:
            raise AudioFormatError(f"expected mono PCM, got shape {x.shape}")
    if x.dtype.kind == "i":
        x = x.astype(np.float64) / 32768.0
    y = resampler.process(x)
    if final:
        y = np.concatenate([y, resampler.flush()])
    return alaw_encode(float_to_int16(y))


def pcm24k_to_clip(pcm24k: np.ndarray, *, gain: float = 1.0) -> Clip:
    """One-shot conversion of a whole utterance, validated against camera limits."""
    x = np.asarray(pcm24k, dtype=np.float64).reshape(-1) * gain
    rs = StatefulResampler24to8()
    alaw = encode_chunk(rs, x, final=True)
    dur = validate_clip(alaw)
    dec = alaw_decode(alaw).astype(np.float64) / 32768.0
    return Clip(alaw, dur, float(np.abs(dec).max()), float(np.sqrt((dec**2).mean())))


class StatefulResampler8to16:
    """Camera uplink: 8 kHz -> 16 kHz (x2 zero-stuff + linear-phase FIR, carried state).

    Output length is exactly 2 x input. The FIR group delay (constant 2.5 ms) is not compensated.
    Chunking-invariant: any split of the input gives identical output.
    """

    def __init__(self, numtaps: int = 81, cutoff_hz: float = 3600.0):
        self.taps = firwin(numtaps, cutoff_hz, fs=16000, window=("kaiser", 7.0)) * 2.0
        self.reset()

    def reset(self) -> None:
        self._zi = np.zeros(len(self.taps) - 1)

    def process(self, pcm8k: np.ndarray) -> np.ndarray:
        x = np.asarray(pcm8k, dtype=np.float64).reshape(-1)
        if not len(x):
            return np.zeros(0, dtype=np.float32)
        up = np.zeros(len(x) * 2)
        up[::2] = x
        y, self._zi = lfilter(self.taps, 1.0, up, zi=self._zi)
        return y.astype(np.float32)


def alaw_to_float16k(resampler: StatefulResampler8to16, alaw: bytes) -> np.ndarray:
    """G.711 A-law bytes -> float32 PCM at 16 kHz in [-1, 1]."""
    pcm = alaw_decode(alaw).astype(np.float64) / 32768.0
    return resampler.process(pcm)
