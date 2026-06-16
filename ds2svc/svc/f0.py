"""F0 extraction (rmvpe + fcpe) and volume extraction.

Ported subset of DDSP-SVC's ``ddsp/vocoder.py`` (MIT). Only the two extractors
the project keeps — **rmvpe** (accurate) and **fcpe** (fast, realtime) — are
included, with the same interpolation/UV handling.
"""
from __future__ import annotations

import numpy as np
import torch

from .assets import rmvpe_checkpoint

_KERNELS: dict = {}


class F0Extractor:
    def __init__(self, method: str = "rmvpe", sample_rate: int = 44100,
                 hop_size: int = 512, f0_min: float = 65, f0_max: float = 800,
                 device: str | None = None):
        assert method in ("rmvpe", "fcpe"), f"unsupported f0 method: {method}"
        self.method = method
        self.sample_rate = sample_rate
        self.hop_size = hop_size
        self.f0_min = f0_min
        self.f0_max = f0_max
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if method == "rmvpe" and "rmvpe" not in _KERNELS:
            from ..pe.rmvpe import RMVPE  # vendored
            ckpt = rmvpe_checkpoint()
            _KERNELS["rmvpe"] = RMVPE(str(ckpt), hop_length=160)
        if method == "fcpe" and "fcpe" not in _KERNELS:
            from torchfcpe import spawn_bundled_infer_model
            _KERNELS["fcpe"] = spawn_bundled_infer_model(device=self.device)

    def extract(self, audio: np.ndarray, uv_interp: bool = True) -> np.ndarray:
        """audio: 1-D float numpy → f0 array of length ``len(audio)//hop + 1``."""
        n_frames = int(len(audio) // self.hop_size) + 1

        if self.method == "rmvpe":
            rmvpe = _KERNELS["rmvpe"]
            f0 = rmvpe.infer_from_audio(audio, self.sample_rate, device=self.device,
                                        thred=0.03, use_viterbi=False)
            f0 = self._regrid(f0, n_frames, src_dt=0.01)
        else:  # fcpe
            fcpe = _KERNELS["fcpe"]
            _audio = torch.from_numpy(audio).float().to(self.device).unsqueeze(0)
            f0 = fcpe(_audio, sr=self.sample_rate, decoder_mode="local_argmax",
                      threshold=0.006).squeeze().cpu().numpy()
            f0 = self._regrid(f0, n_frames, src_dt=0.01)

        if uv_interp:
            uv = f0 == 0
            if len(f0[~uv]) > 0:
                f0[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f0[~uv])
            f0[f0 < self.f0_min] = self.f0_min
        return f0

    def _regrid(self, f0: np.ndarray, n_frames: int, src_dt: float) -> np.ndarray:
        """Resample a f0 curve from its native frame rate onto the target grid,
        interpolating voiced regions and re-masking unvoiced (DDSP-SVC method)."""
        uv = f0 == 0
        if len(f0[~uv]) > 0:
            f0[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f0[~uv])
        origin_time = src_dt * np.arange(len(f0))
        target_time = self.hop_size / self.sample_rate * np.arange(n_frames)
        f0_t = np.interp(target_time, origin_time, f0)
        uv_t = np.interp(target_time, origin_time, uv.astype(float)) > 0.5
        f0_t[uv_t] = 0
        return f0_t


class VolumeExtractor:
    def __init__(self, hop_size: int = 512, win_size: int = 2048):
        self.hop_size = hop_size
        self.win_size = win_size

    def extract(self, audio: np.ndarray) -> np.ndarray:
        n_frames = int(len(audio) // self.hop_size) + 1
        a = np.pad(audio, (self.win_size // 2, (self.win_size + 1) // 2), mode="reflect")
        a2 = a ** 2
        mean = np.array([np.mean(a[n * self.hop_size: n * self.hop_size + self.win_size])
                         for n in range(n_frames)])
        ms = np.array([np.mean(a2[n * self.hop_size: n * self.hop_size + self.win_size])
                       for n in range(n_frames)])
        return np.sqrt(np.clip(ms - mean ** 2, 0, None))
