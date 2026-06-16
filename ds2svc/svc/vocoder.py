"""pc-nsf-hifigan vocoder wrapper: mel[128] + f0 → waveform.

Two back-ends:

1. **DiffSinger PyTorch** (preferred) — loads the native ``Generator`` from the
   DiffSinger checkpoint (``assets/pc_nsf_hifigan/model.ckpt`` + ``config.json``).
   Provides ``__call__(mel, f0) → waveform`` directly, using the ``mini_nsf``
   fast-sine source.
2. **ONNX** (fallback) — loads the exported ONNX model from the same ONNX file.

Used by the DDSP-SVS pipeline to turn restored mel into audio.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .assets import pc_nsf_hifigan_torch, pc_nsf_hifigan_onnx


class NsfHifiganVocoder:
    """Unified vocoder: auto-selects DiffSinger PyTorch model (preferred) or
    ONNX fallback based on what is available under ``assets/pc_nsf_hifigan/``.

    ``infer(mel, f0) → waveform`` accepts numpy arrays.
    """
    SR = 44100
    HOP = 512
    MEL_BINS = 128

    def __init__(self, device: str | None = None, providers=None):
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._providers = providers
        self._torch_impl: Optional[DiffSingerVocoder] = None
        self._ort_impl: Optional[OnnxVocoder] = None

        ckpt = pc_nsf_hifigan_torch()
        if ckpt is not None:
            self._torch_impl = DiffSingerVocoder(ckpt, device=self._device)
        else:
            onnx_path = pc_nsf_hifigan_onnx()
            if onnx_path is None:
                raise FileNotFoundError(
                    "pc-nsf-hifigan not found. Place either:\n"
                    "  - assets/pc_nsf_hifigan/model.ckpt + config.json (DiffSinger PyTorch, preferred)\n"
                    "  - assets/pc_nsf_hifigan/model.onnx (ONNX fallback)\n"
                    "See MANUAL_DOWNLOADS.md for where to obtain these."
                )
            self._ort_impl = OnnxVocoder(onnx_path, providers=providers)

    def infer(self, mel: np.ndarray, f0: np.ndarray) -> np.ndarray:
        if self._torch_impl is not None:
            return self._torch_impl(mel, f0)
        return self._ort_impl(mel, f0)


class DiffSingerVocoder:
    """PyTorch back-end: DiffSinger ``pc_nsf_hifigan_44.1k_hop512_128bin``.

    Loads the checkpoint, removes weight_norm, runs on ``device``.
    """

    def __init__(self, ckpt_path: str | Path, device: str = "cpu"):
        self.device = device
        from .vendored_nsf_hifigan.models import Generator, load_model
        # load_model returns (generator, config_dict)
        ckpt_path = Path(ckpt_path)
        gen, config = load_model(ckpt_path)
        self.generator = gen.to(device).eval()
        self.hop_size = config.get("hop_size", 512)

    @torch.no_grad()
    def __call__(self, mel: np.ndarray, f0: np.ndarray) -> np.ndarray:
        """mel: [1, T, 128]  f0: [1, T] → waveform [N] float32"""
        T = mel.shape[1]
        mel_t = torch.from_numpy(mel).float().to(self.device)
        f0_t = torch.from_numpy(f0).float().to(self.device)
        if f0_t.dim() == 2:
            f0_t = f0_t
        # Generator expects [B, 128, T] mel and [B, T] f0
        wav = self.generator(mel_t.transpose(1, 2), f0_t)
        return wav.squeeze().cpu().numpy().astype(np.float32)


class OnnxVocoder:
    """ONNX fallback back-end."""

    def __init__(self, onnx_path: str | Path, providers=None):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(onnx_path), so,
                                         providers=providers or ["CPUExecutionProvider"])
        self.hop_size = 512

    def __call__(self, mel: np.ndarray, f0: np.ndarray) -> np.ndarray:
        T = mel.shape[1]
        if f0.shape[1] != T:
            f0 = f0[:, :T] if f0.shape[1] > T else np.pad(f0, ((0, 0), (0, T - f0.shape[1])))
        wav = self.sess.run(None, {"mel": np.ascontiguousarray(mel.astype(np.float32)),
                                    "f0": np.ascontiguousarray(f0.astype(np.float32))})[0]
        return wav.squeeze().astype(np.float32)
