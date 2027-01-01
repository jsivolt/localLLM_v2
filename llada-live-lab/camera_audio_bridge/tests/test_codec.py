import audioop
import numpy as np
import pytest
from camera_audio_bridge.audio_codec import *


def test_alaw_matches_reference_exhaustively():
    x = np.arange(-32768, 32768, dtype="<i2")
    assert alaw_encode(x) == audioop.lin2alaw(x.tobytes(), 2)
    assert alaw_decode(bytes(range(256))).tobytes() == audioop.alaw2lin(bytes(range(256)), 2)


def test_chunked_resampling_equals_oneshot():
    sig = np.random.default_rng(0).normal(0, .2, 72000)
    a = StatefulResampler24to8(); ref = np.concatenate([a.process(sig), a.flush()])
    r = StatefulResampler24to8(); rng = np.random.default_rng(1); parts = []; i = 0
    while i < len(sig):
        n = int(rng.integers(1, 2500)); parts.append(r.process(sig[i:i + n])); i += n
    out = np.concatenate(parts + [r.flush()])
    assert len(out) == len(ref) == 24000 and np.abs(out - ref).max() < 1e-9


def test_80ms_frames_total_length_exact_after_flush():
    r = StatefulResampler24to8()
    n = sum(len(r.process(np.zeros(1920))) for _ in range(5)) + len(r.flush())
    assert n == 5 * 640


def test_tone_preserved_and_clip_limits():
    t = np.arange(24000) / 24000
    clip = pcm24k_to_clip(0.5 * np.sin(2 * np.pi * 440 * t))
    assert len(clip.alaw) == 8000 and validate_clip(clip.alaw) == 1000
    with pytest.raises(AudioFormatError): validate_clip(b"\xd5" * 80001)
    with pytest.raises(AudioFormatError): validate_clip(b"")
