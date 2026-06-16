"""End-to-end pipeline test on a short synthetic audio segment.

Exercises the **full** chain (ContentVec → f0 → volume → SVC ONNX → optional
vocoder → wav) for both restored model types. Requires the extracted artifacts
under ``artifacts/`` and the pc-nsf-hifigan vocoder for the DDSP path.
"""
from __future__ import annotations

import numpy as np
import pytest
from pathlib import Path

from ds2svc.svc.assets import contentvec_repo, pc_nsf_hifigan_onnx

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _synth(dur: float = 2.0, sr: int = 44100, f0: float = 220.0) -> np.ndarray:
    # voiced tone + a quiet noise tail -> exercises voiced/unvoiced regions
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    wav = 0.3 * np.sin(2 * np.pi * f0 * t)
    wav[-sr // 4:] = 0.05 * np.random.default_rng(0).standard_normal(sr // 4)
    return wav.astype(np.float32)


@pytest.fixture(scope="module")
def audio_sr():
    sr = 44100
    return _synth(dur=2.0, sr=sr), sr


def _have_contentvec() -> bool:
    """ContentVec needs either a local copy or HF access — skip if neither."""
    if Path(contentvec_repo()).exists():
        return True
    # Hub access — best-effort
    try:
        import huggingface_hub  # noqa: F401
        return True
    except ImportError:
        return False


def test_rvc_pipeline(audio_sr):
    pytest.importorskip("torchfcpe")
    if not _have_contentvec():
        pytest.skip("ContentVec unavailable")
    art = PROJECT_ROOT / "artifacts" / "sample-rvc"
    if not (art / "svc_rvc.onnx").exists():
        pytest.skip("sample-rvc artifact not extracted")
    from ds2svc.svc.pipeline import load_model
    audio, sr = audio_sr
    m = load_model(art)
    assert m.hop_size == 882
    assert m.model_sr == 44100
    wav, out_sr = m.infer(audio, sr, key_shift=0.0, f0_method="fcpe")
    # RVC: 50fps -> 1 frame ≈ 882 samples @ 44.1k. ~2s input → ~2s output
    # (a few % drift acceptable due to frame quantisation).
    assert out_sr == 44100
    assert wav.dtype == np.float32
    assert wav.ndim == 1
    assert 1.8 * out_sr < wav.shape[0] < 2.2 * out_sr
    assert np.isfinite(wav).all()
    assert np.max(np.abs(wav)) > 1e-3   # non-silent


def test_ddsp_pipeline(audio_sr):
    pytest.importorskip("torchfcpe")
    if not _have_contentvec():
        pytest.skip("ContentVec unavailable")
    if pc_nsf_hifigan_onnx() is None:
        pytest.skip("pc-nsf-hifigan vocoder not in assets/")
    art = PROJECT_ROOT / "artifacts" / "sample-ddsp"
    if not (art / "svc_ddsp.onnx").exists():
        pytest.skip("sample-ddsp artifact not extracted")
    from ds2svc.svc.pipeline import load_model
    audio, sr = audio_sr
    m = load_model(art)
    assert m.hop_size == 512
    assert m.model_sr == 44100
    wav, out_sr = m.infer(audio, sr, key_shift=0.0, f0_method="fcpe")
    # DDSP: hop 512 @ 44.1k, vocoder is sample-aligned.
    assert out_sr == 44100
    assert wav.dtype == np.float32
    assert wav.ndim == 1
    assert 1.8 * out_sr < wav.shape[0] < 2.2 * out_sr
    assert np.isfinite(wav).all()
    assert np.max(np.abs(wav)) > 1e-3
