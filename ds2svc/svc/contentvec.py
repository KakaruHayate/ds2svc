"""ContentVec units encoder (``contentvec768l12``).

Uses the ``lengyue233/content-vec-best`` transformers checkpoint via
``HubertModelWithFinalProj``; the 768-dim ``last_hidden_state`` is the unit
feature consumed by both restored SVC model types.

Frame alignment mirrors DDSP-SVC's ``Units_Encoder.encode``: ContentVec runs at
16 kHz / 320-sample hop, and units are gathered onto the target frame grid
(``sample_rate``/``hop_size``) by nearest index.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torchaudio.transforms import Resample
from transformers import HubertModel, HubertConfig

from .assets import contentvec_repo


class HubertModelWithFinalProj(HubertModel):
    """HuBERT with the extra ``final_proj`` layer present in ContentVec ckpts."""

    def __init__(self, config):
        super().__init__(config)
        self.final_proj = torch.nn.Linear(config.hidden_size, config.classifier_proj_size)


class ContentVec:
    """ContentVec (768-dim, layer-12) units encoder.

    ``encode(audio, sample_rate, hop_size)`` returns ``[1, n_frames, 768]`` aligned
    to the model's frame grid.
    """

    SR = 16000
    HOP = 320

    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ref = contentvec_repo()
        self.model = HubertModelWithFinalProj.from_pretrained(ref).to(self.device).eval()
        self._resamplers: dict[str, Resample] = {}

    @torch.no_grad()
    def _to_16k(self, audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
        if sample_rate == self.SR:
            return audio
        key = str(sample_rate)
        if key not in self._resamplers:
            self._resamplers[key] = Resample(sample_rate, self.SR,
                                             lowpass_filter_width=128).to(self.device)
        return self._resamplers[key](audio)

    @torch.no_grad()
    def encode(self, audio: torch.Tensor, sample_rate: int, hop_size: int) -> torch.Tensor:
        """
        Args:
            audio: [1, n_samples] float waveform at ``sample_rate``
            sample_rate: input SR (e.g. 44100)
            hop_size: target frame hop at the model SR (e.g. 512 for 44.1k)
        Returns:
            units: [1, n_frames, 768]
        """
        audio = audio.to(self.device)
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        audio16 = self._to_16k(audio, sample_rate)
        if audio16.size(-1) < 400:
            audio16 = F.pad(audio16, (0, 400 - audio16.size(-1)))
        units = self.model(audio16)["last_hidden_state"]  # [1, U, 768]

        # align to target frame grid (DDSP-SVC convention)
        n_frames = audio.size(-1) // hop_size + 1
        ratio = (hop_size / sample_rate) / (self.HOP / self.SR)
        idx = torch.clamp(
            torch.round(ratio * torch.arange(n_frames, device=self.device)).long(),
            max=units.size(1) - 1,
        )
        return torch.gather(units, 1, idx[None, :, None].repeat(1, 1, units.size(-1)))
