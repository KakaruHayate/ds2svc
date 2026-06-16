"""Unified SVC inference pipeline.

Both restored model types share the front end ``audio → (units, f0[, volume])``
and differ only at the back:

* **RVC** (``svc_rvc.onnx``): ``(cvec_units, f0) → waveform`` directly (built-in
  NSF decoder); volume is ignored.
* **DDSP** (``svc_ddsp.onnx``): ``(cvec_units, f0, volume) → mel[128]`` → fed to
  ``pc-nsf-hifigan`` for the waveform.

``infer(audio, sr, key_shift, f0_method)`` returns ``(wav, out_sr)``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .contentvec import ContentVec
from .f0 import F0Extractor, VolumeExtractor
from .vocoder import NsfHifiganVocoder


@dataclass
class InferConfig:
    sample_rate: int = 44100
    hop_size: int = 512
    f0_method: str = "rmvpe"      # 'rmvpe' | 'fcpe'
    key_shift: float = 0.0        # semitones
    f0_min: float = 65.0
    f0_max: float = 800.0


class _Frontend:
    """Lazily-constructed shared feature extractors (ContentVec/f0/volume)."""

    def __init__(self, device: str | None = None):
        self.device = device
        self._cv: Optional[ContentVec] = None
        self._vol = VolumeExtractor()
        self._f0_cache: dict[str, F0Extractor] = {}

    @property
    def contentvec(self) -> ContentVec:
        if self._cv is None:
            self._cv = ContentVec(device=self.device)
        return self._cv

    def f0(self, method: str, sr: int, hop: int) -> F0Extractor:
        key = f"{method}-{sr}-{hop}"
        if key not in self._f0_cache:
            self._f0_cache[key] = F0Extractor(method, sr, hop, device=self.device)
        return self._f0_cache[key]

    def volume(self) -> VolumeExtractor:
        return self._vol


class SvcModel:
    """Base: loads an extracted SVC ONNX + its ds2svc_meta.json."""

    def __init__(self, model_dir: str | Path, frontend: Optional[_Frontend] = None,
                 device: str | None = None, providers=None):
        self.model_dir = Path(model_dir)
        meta_path = self.model_dir / "ds2svc_meta.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        m = self.meta.get("meta", {})
        # Model-specific frame grid: each disguised source uses a different hop
        # (RVC: 882 = 50fps; DDSP: 512 = block_size). Pipeline MUST align units
        # to this hop or the output will be the wrong length.
        self.model_sr = int(m.get("output_sample_rate", 44100))
        self.hop_size = int(m.get("hop_size", 512))
        self.frontend = frontend or _Frontend(device=device)
        self._providers = providers or ["CPUExecutionProvider"]

    # -- shared feature extraction -----------------------------------------

    def _features(self, audio: np.ndarray, sr: int, cfg: InferConfig):
        """Resample input to the model's SR, then extract aligned units/f0/volume.

        Both restored model types need their features sampled at *the model's*
        ``(sample_rate, hop_size)`` — not the input audio's.
        """
        import torch
        audio_model = self._to_model_sr(audio, sr)
        units = self.frontend.contentvec.encode(
            torch.from_numpy(audio_model).float(), self.model_sr, self.hop_size
        ).cpu().numpy().astype(np.float32)                                  # [1,T,768]
        f0 = self.frontend.f0(cfg.f0_method, self.model_sr, self.hop_size).extract(audio_model)
        f0 = f0 * (2.0 ** (cfg.key_shift / 12.0))
        vol = VolumeExtractor(self.hop_size).extract(audio_model)

        T = min(units.shape[1], len(f0), len(vol))
        units = units[:, :T]
        f0 = f0[None, :T].astype(np.float32)
        vol = vol[None, :T].astype(np.float32)
        return units, f0, vol

    def _to_model_sr(self, audio: np.ndarray, sr: int) -> np.ndarray:
        if sr == self.model_sr:
            return audio.astype(np.float32, copy=False)
        # use librosa for quality resampling on the analysis side
        import librosa
        return librosa.resample(audio.astype(np.float32), orig_sr=sr,
                                target_sr=self.model_sr)


class RvcSvcModel(SvcModel):
    """RVC: units+f0 → waveform (built-in NSF)."""

    def __init__(self, model_dir, **kw):
        super().__init__(model_dir, **kw)
        import onnxruntime as ort
        so = ort.SessionOptions(); so.log_severity_level = 3
        onnx_path = self.model_dir / "svc_rvc.onnx"
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=self._providers)
        self.out_sr = self.model_sr

    def infer(self, audio: np.ndarray, sr: int, key_shift: float = 0.0,
              f0_method: str = "rmvpe"):
        cfg = InferConfig(f0_method=f0_method, key_shift=key_shift,
                          sample_rate=self.model_sr, hop_size=self.hop_size)
        units, f0, _vol = self._features(audio, sr, cfg)
        wav = self.sess.run(None, {"cvec_units": units, "f0": f0})[0]
        return wav.squeeze().astype(np.float32), self.out_sr


class DdspSvcModel(SvcModel):
    """DDSP: units+f0+volume → mel → pc-nsf-hifigan → waveform."""

    def __init__(self, model_dir, vocoder: Optional[NsfHifiganVocoder] = None, **kw):
        super().__init__(model_dir, **kw)
        import onnxruntime as ort
        so = ort.SessionOptions(); so.log_severity_level = 3
        onnx_path = self.model_dir / "svc_ddsp.onnx"
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=self._providers)
        self.vocoder = vocoder or NsfHifiganVocoder(providers=self._providers)
        self.out_sr = self.vocoder.SR

    def infer(self, audio: np.ndarray, sr: int, key_shift: float = 0.0,
              f0_method: str = "rmvpe"):
        cfg = InferConfig(f0_method=f0_method, key_shift=key_shift,
                          sample_rate=self.model_sr, hop_size=self.hop_size)
        units, f0, vol = self._features(audio, sr, cfg)
        mel = self.sess.run(None, {"cvec_units": units, "f0": f0, "volume": vol})[0]
        wav = self.vocoder.infer(mel, f0)
        return wav.astype(np.float32), self.out_sr


def load_model(model_dir: str | Path, **kw) -> SvcModel:
    """Factory: pick the right model class from ``ds2svc_meta.json`` / files."""
    model_dir = Path(model_dir)
    meta_path = model_dir / "ds2svc_meta.json"
    kind = None
    if meta_path.exists():
        kind = json.loads(meta_path.read_text(encoding="utf-8")).get("kind")
    if kind == "utai_rvc" or (model_dir / "svc_rvc.onnx").exists():
        return RvcSvcModel(model_dir, **kw)
    if kind == "ddsp_svs" or (model_dir / "svc_ddsp.onnx").exists():
        return DdspSvcModel(model_dir, **kw)
    raise ValueError(f"Cannot determine SVC model type in {model_dir}")
