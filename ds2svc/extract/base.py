"""Extractor base: turn a disguised voicebank into a clean SVC artifact."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

from ..voicebank.reader import VoicebankReader
from ..voicebank.schema import BankManifest


@dataclass
class ExtractionResult:
    """Describes what an extractor wrote to disk."""

    kind: str                      # 'utai_rvc' | 'ddsp_svs'
    out_dir: str
    files: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def write_meta(self) -> None:
        Path(self.out_dir, "ds2svc_meta.json").write_text(
            json.dumps({"kind": self.kind, "meta": self.meta, "files": self.files},
                       indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def summary(self) -> str:
        lines = [f"extracted: {self.kind}", f"  out: {self.out_dir}"]
        lines += [f"  - {f}" for f in self.files]
        return "\n".join(lines)


class Extractor(ABC):
    """ABC for per-source extractors.

    Subclasses operate on an open :class:`VoicebankReader` + resolved
    :class:`BankManifest`, write artifacts under ``out_dir``, and return an
    :class:`ExtractionResult`.
    """

    kind: str = "base"

    def __init__(self, reader: VoicebankReader, manifest: BankManifest):
        self.reader = reader
        self.manifest = manifest

    @abstractmethod
    def extract(self, out_dir: str | Path) -> ExtractionResult: ...
