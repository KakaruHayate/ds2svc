"""Detection rule engine: is a voicebank a legit DiffSinger, or a disguised SVC?

Philosophy (per project guidance): **trust the ONNX graph internals, not the
config**. External features (mel bins, hop size, vocoder name) are easy to fake
or, conversely, look abnormal on legit-but-unusual banks. They are recorded as
*supporting* evidence only; the verdict is driven by structural signatures:

* **UTAI / RVC** — the payload graph (usually the packed *vocoder*) is an RVC
  ``SynthesizerTrn``: it contains a **normalizing flow** (``net_g/flow``) beside a
  prior/posterior encoder (``net_g/enc_p``) and an NSF decoder (``net_g/dec``).
  No legit DiffSinger vocoder (HiFi-GAN family) has a normalizing flow.

* **DDSP-SVS** — the *acoustic* graph embeds a DDSP-SVC synthesiser: a real
  **``STFT`` op** (legit DiffSinger acoustics have zero) and module scopes
  ``ddsp_model/unit2ctrl``, ``ddsp_model/istft_method``, ``ddsp_model/melext``,
  and a ``backend_reflow``/``velocity_fn`` ReFlow stage.

* **legit** — neither disguise signature fires.

Crucially we do **not** use Sin/Cos/CumSum/RandomNormalLike as evidence: those
appear in genuine DiffSinger diffusion backbones too (verified against a real
bank).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .onnx_probe import OnnxProbe, probe_bytes
from ..voicebank.reader import VoicebankReader
from ..voicebank.schema import BankManifest

# verdict threshold: strong internal signatures score >= this on their own.
_THRESHOLD = 0.8


class Verdict(str, Enum):
    LEGIT = "legit"
    UTAI_RVC = "utai_rvc"
    DDSP_SVS = "ddsp_svs"
    UNKNOWN = "unknown"


@dataclass
class CategoryScore:
    score: float = 0.0
    evidence: list[str] = field(default_factory=list)

    def add(self, weight: float, msg: str) -> None:
        self.score += weight
        self.evidence.append(f"[+{weight:.2f}] {msg}")


@dataclass
class DetectionReport:
    verdict: Verdict
    confidence: float
    evidence: list[str]
    rvc_score: float
    ddsp_score: float
    acoustic_probe: Optional[OnnxProbe] = None
    vocoder_probe: Optional[OnnxProbe] = None

    @property
    def is_disguised(self) -> bool:
        return self.verdict in (Verdict.UTAI_RVC, Verdict.DDSP_SVS)

    def summary(self) -> str:
        lines = [
            f"verdict   : {self.verdict.value}  (confidence {self.confidence:.2f})",
            f"scores    : rvc={self.rvc_score:.2f}  ddsp={self.ddsp_score:.2f}",
            "evidence  :",
        ]
        lines += [f"    {e}" for e in self.evidence] or ["    (none)"]
        return "\n".join(lines)


# ── individual signature scorers ──────────────────────────────────────────

def _looks_unusual_vocoder(mel_bins, hop) -> bool:
    """A genuine mel vocoder is ~128 bins / hop 512. RVC-as-vocoder smuggles the
    768-dim ContentVec feature through 'num_mel_bins' and uses an odd hop."""
    if mel_bins is not None and mel_bins >= 384:
        return True
    if hop is not None and hop not in (128, 240, 256, 300, 320, 480, 512):
        return True
    return False


def _score_rvc(probes: list[tuple[str, OnnxProbe]], manifest: BankManifest) -> CategoryScore:
    cs = CategoryScore()
    for where, p in probes:
        if p is None:
            continue
        has_flow = p.has_scope("net_g", "flow") or p.scope_hit("/flow") and p.scope_hit("enc_p")
        has_encp = p.has_scope("net_g", "enc_p") or p.scope_hit("enc_p")
        has_dec = p.scope_hit("net_g/dec") or p.scope_hit(".dec.") or p.scope_hit("/dec/")
        # decisive: normalizing flow + prior encoder = RVC SynthesizerTrn
        if has_flow and has_encp:
            cs.add(1.0, f"{where}: RVC SynthesizerTrn (net_g/enc_p + net_g/flow scopes)")
        elif has_flow:
            cs.add(0.6, f"{where}: normalizing-flow scope present (net_g/flow)")
        if has_dec and (has_flow or has_encp):
            cs.add(0.2, f"{where}: NSF decoder scope (net_g/dec)")
        # speaker-embedding table 109x256 + ContentVec 768 input are RVC v2 hallmarks
        if p.init_dims.get(109) and p.init_dims.get(768):
            cs.add(0.3, f"{where}: emb_g[109,*] + 768-dim feature weights")
        # I/O shape: (feat[768], f0) -> waveform
        out_is_wave = any(o.name.lower() in ("waveform", "audio", "wav") for o in p.outputs)
        in_768 = any(768 in (i.shape or ()) for i in p.inputs)
        if out_is_wave and in_768:
            cs.add(0.3, f"{where}: I/O = (feat[768], f0) -> waveform")
    # supporting (config only) — never decisive on its own
    voc = manifest.vocoder
    if voc is not None:
        if "rvc" in voc.name.lower():
            cs.add(0.3, f"vocoder name declares RVC ({voc.name!r})")
        if _looks_unusual_vocoder(voc.num_mel_bins, voc.hop_size):
            cs.add(0.3, f"vocoder.yaml abnormal (mel_bins={voc.num_mel_bins}, hop={voc.hop_size})")
    if _looks_unusual_vocoder(manifest.num_mel_bins, manifest.hop_size):
        cs.add(0.2, f"dsconfig abnormal (mel_bins={manifest.num_mel_bins}, hop={manifest.hop_size})")
    return cs


def _score_ddsp(aco: Optional[OnnxProbe], manifest: BankManifest) -> CategoryScore:
    cs = CategoryScore()
    if aco is None:
        return cs
    # decisive: DDSP-SVC synthesiser module scopes inside the acoustic graph
    ddsp_scopes = [
        ("ddsp_model/unit2ctrl", aco.scope_hit("ddsp_model/unit2ctrl") or aco.scope_hit("unit2ctrl")),
        ("ddsp_model/istft", aco.scope_hit("istft_method") or aco.scope_hit("istft")),
        ("ddsp_model/melext", aco.scope_hit("melext")),
        ("backend_reflow/velocity_fn", aco.scope_hit("backend_reflow") or
            (aco.scope_hit("velocity_fn") and aco.scope_hit("ddsp"))),
    ]
    hit_names = [name for name, hit in ddsp_scopes if hit]
    if len(hit_names) >= 2:
        cs.add(1.0, f"acoustic: DDSP-SVC scopes {hit_names}")
    elif len(hit_names) == 1:
        cs.add(0.5, f"acoustic: DDSP-SVC scope {hit_names}")
    # STFT op: present in DDSP synthesiser, absent in legit DiffSinger acoustics
    if aco.has_op("STFT"):
        cs.add(0.7, f"acoustic: STFT op x{aco.op('STFT')} (legit acoustics have 0)")
    # generic ddsp keyword corroboration
    if aco.scope_hit("ddsp") and not hit_names:
        cs.add(0.3, "acoustic: 'ddsp' appears in node names")
    return cs


# ── public API ─────────────────────────────────────────────────────────────

def detect(manifest: BankManifest, reader: VoicebankReader) -> DetectionReport:
    """Classify a bank from its manifest, probing the acoustic (+ vocoder) ONNX."""
    aco_probe = probe_bytes(reader.read_member(manifest.acoustic_member))
    voc_probe = None
    if manifest.vocoder is not None:
        voc_probe = probe_bytes(reader.read_member(manifest.vocoder.model_member))

    # RVC payload usually lives in the vocoder graph, but scan both to be safe.
    rvc = _score_rvc(
        [("vocoder", voc_probe), ("acoustic", aco_probe)], manifest
    )
    ddsp = _score_ddsp(aco_probe, manifest)

    rvc_s = min(rvc.score, 1.5)
    ddsp_s = min(ddsp.score, 1.5)

    if rvc_s >= _THRESHOLD and rvc_s >= ddsp_s:
        verdict = Verdict.UTAI_RVC
        evidence = rvc.evidence
        confidence = min(1.0, rvc_s)
    elif ddsp_s >= _THRESHOLD:
        verdict = Verdict.DDSP_SVS
        evidence = ddsp.evidence
        confidence = min(1.0, ddsp_s)
    else:
        verdict = Verdict.LEGIT
        evidence = ["no RVC flow signature in vocoder/acoustic graph",
                    "no DDSP-SVC scopes or STFT op in acoustic graph"]
        confidence = min(1.0, 1.0 - max(rvc_s, ddsp_s))

    return DetectionReport(
        verdict=verdict,
        confidence=confidence,
        evidence=evidence,
        rvc_score=rvc_s,
        ddsp_score=ddsp_s,
        acoustic_probe=aco_probe,
        vocoder_probe=voc_probe,
    )


def detect_zip(zip_path) -> DetectionReport:
    """Convenience: open a zip, resolve manifest, detect."""
    with VoicebankReader(zip_path) as vb:
        return detect(vb.manifest, vb)
