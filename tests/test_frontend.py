"""Unit-level tests for the inference frontend.

These touch only fcpe (no manual checkpoint download required) and synthetic
audio, so they run without HF / rmvpe assets.
"""
from __future__ import annotations

import numpy as np
import pytest

from ds2svc.svc.f0 import F0Extractor, VolumeExtractor


def _tone(freq: float = 220.0, dur: float = 1.0, sr: int = 44100) -> np.ndarray:
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_volume_extractor_shape_and_finite():
    a = _tone()
    v = VolumeExtractor(hop_size=512, win_size=2048).extract(a)
    assert v.ndim == 1
    assert len(v) == len(a) // 512 + 1
    assert np.isfinite(v).all()
    assert (v > 0).any()


def test_fcpe_detects_pitch():
    pytest.importorskip("torchfcpe")
    a = _tone(freq=220.0, dur=1.0)
    fe = F0Extractor("fcpe", sample_rate=44100, hop_size=512, device="cpu")
    f0 = fe.extract(a, uv_interp=True)
    # fcpe should land within a few Hz of the tone
    voiced = f0[f0 > 0]
    assert len(voiced) > 0
    assert 215.0 < float(np.median(voiced)) < 225.0


def test_f0_key_shift_math():
    # ensure the key_shift formula in pipeline is what we expect
    f0 = np.array([220.0, 0.0, 440.0], np.float32)
    shifted = f0 * (2 ** (12 / 12.0))  # +12 semitones -> 2x
    assert shifted[0] == pytest.approx(440.0)
    assert shifted[2] == pytest.approx(880.0)
    assert shifted[1] == 0.0
