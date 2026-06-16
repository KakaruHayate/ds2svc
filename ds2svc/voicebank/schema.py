"""Parsed representation of an OpenUTAU-compatible DiffSinger voicebank.

All paths are *zip member paths* (posix, '/'-separated) so a
:class:`~ds2svc.voicebank.reader.VoicebankReader` can pull bytes straight out of
the archive without extracting the whole thing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class VocoderManifest:
    """A packed vocoder (the ``dsvocoder/`` folder), if the bank ships one."""

    yaml_member: str
    """Zip member path of ``vocoder.yaml``."""
    name: str
    """``name`` field declared inside ``vocoder.yaml`` (e.g. ``s2h_rvc_vocoder``)."""
    model_member: str
    """Resolved zip member path of the vocoder ONNX, relative to the yaml."""
    config: dict = field(default_factory=dict)
    """Raw parsed ``vocoder.yaml`` contents."""

    @property
    def num_mel_bins(self) -> Optional[int]:
        return self.config.get("num_mel_bins")

    @property
    def hop_size(self) -> Optional[int]:
        return self.config.get("hop_size")

    @property
    def sample_rate(self) -> Optional[int]:
        return self.config.get("sample_rate")


@dataclass
class BankManifest:
    """Everything we need to locate and reason about a bank's models.

    The ``acoustic`` ONNX and the packed vocoder ONNX are resolved *relative to
    the yaml that references them* — banks in the wild move these around, so we
    never hard-code locations.
    """

    root: str
    """Common folder prefix inside the zip (``''`` for a flat archive)."""
    dsconfig_member: str
    """Zip member of the acoustic ``dsconfig.yaml`` (the one with an ``acoustic`` key)."""
    config: dict
    """Raw parsed acoustic ``dsconfig.yaml``."""
    acoustic_member: str
    """Resolved zip member path of the acoustic ONNX."""
    vocoder: Optional[VocoderManifest] = None
    """Packed vocoder, or ``None`` when the bank relies on a host-provided one."""

    # -- convenience accessors onto the acoustic config --------------------

    @property
    def vocoder_field(self) -> Optional[str]:
        """Raw ``vocoder:`` value in dsconfig (folder name *or* vocoder name —
        unreliable, kept for evidence/logging only)."""
        return self.config.get("vocoder")

    @property
    def num_mel_bins(self) -> Optional[int]:
        return self.config.get("num_mel_bins")

    @property
    def hop_size(self) -> Optional[int]:
        return self.config.get("hop_size")

    @property
    def sample_rate(self) -> Optional[int]:
        return self.config.get("sample_rate")

    def summary(self) -> str:
        v = self.vocoder
        voc = f"{v.name} -> {v.model_member}" if v else "(host-provided / none)"
        return (
            f"BankManifest(root={self.root!r}\n"
            f"  dsconfig   = {self.dsconfig_member}\n"
            f"  acoustic   = {self.acoustic_member}\n"
            f"  vocoder    = {voc}\n"
            f"  mel_bins   = {self.num_mel_bins}, hop = {self.hop_size}, sr = {self.sample_rate})"
        )
