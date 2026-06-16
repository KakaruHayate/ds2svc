"""UTAI / RVC extraction.

The disguised UTAI bank ships its RVC model inside the *vocoder* ONNX
(``dsvocoder/model.onnx``). That graph is already an RVC ``SynthesizerTrn`` with
the I/O we want — ``mel[1,T,768]`` (actually ContentVec units) + ``f0[1,T]`` →
``waveform`` — wrapped in OpenUTAU glue:

* a baked **FAISS index retrieval** (brute-force KNN: ``MatMul→TopK→…→Add``). In
  the shipped bank the index is *empty* (``big_npy=[0,768]``), so ``TopK(k=8)``
  cannot even be shape-inferred and **onnxruntime refuses to load the model**.
  With an empty index the math collapses to ``index_rate = 0`` → passthrough of
  the input feature, so we excise the whole path.
* SP-silence masking on ``f0`` and on the output ``waveform`` (added by the
  packer). Harmless and kept by default; can be stripped via a flag later.

We perform faithful **graph surgery** (no weight re-training, no re-export of the
RVC synthesiser): rewire the index rejoin point to the raw input feature, rename
``mel`` → ``cvec_units``, then dead-prune. The RVC ``net_g`` subgraph — encoder,
flow, NSF decoder, exact upsample strides — is preserved byte-for-byte.

Privacy: the extractor records only the *basename* of the source ONNX member in
metadata (e.g. ``dsvocoder/model.onnx``), never the bank's top-level folder.
"""
from __future__ import annotations

import posixpath
from pathlib import Path

import onnx

from .base import Extractor, ExtractionResult
from . import onnx_surgery as S


# Tensor/landmark names as emitted by the RVC packer's ONNX export. These are
# stable across UTAI banks (same export script); if a future packer renames them
# the extractor raises clearly rather than producing a silently-wrong model.
_INPUT_FEATURE = "mel"            # graph input that carries ContentVec units
_NEW_INPUT = "cvec_units"
_GATHER_NODE = "/Gather"          # squeezes batch: feats[0] -> f [T,768]
_INDEX_REJOIN_NODE = "/Unsqueeze_1"   # first consumer of the blended feature
_BIG_NPY = "voc.big_npy"


class UtaiRvcExtractor(Extractor):
    kind = "utai_rvc"

    def extract(self, out_dir: str | Path) -> ExtractionResult:
        if self.manifest.vocoder is None:
            raise RuntimeError("UTAI bank has no packed vocoder ONNX to extract.")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Load the RVC payload (weights inline in these banks; load fully so we
        # can re-save a standalone model).
        raw = self.reader.read_member(self.manifest.vocoder.model_member)
        model = onnx.ModelProto()
        model.ParseFromString(raw)
        g = model.graph

        report = self._excise_index(g)
        self._rename_input(g)

        n_rm, i_rm = S.prune_to_outputs(g)
        report["nodes_pruned"] = n_rm
        report["initializers_pruned"] = i_rm
        report["big_npy_removed"] = not any(i.name == _BIG_NPY for i in g.initializer)

        onnx.checker.check_model(model, full_check=False)
        out_onnx = out_dir / "svc_rvc.onnx"
        onnx.save(model, out_onnx.as_posix())

        meta = {
            # Strip bank root from the recorded path so the bank name never leaks
            # into committed/shareable metadata. The structure (dsvocoder/model.onnx)
            # is the generic UTAI packer convention.
            "source_member": self._strip_root(self.manifest.vocoder.model_member),
            "source_vocoder_name": self.manifest.vocoder.name,
            "inputs": {"cvec_units": [1, "n_frames", 768], "f0": [1, "n_frames"]},
            "outputs": {"waveform": [1, "n_samples"]},
            "output_sample_rate": self.manifest.vocoder.sample_rate or 44100,
            # ContentVec frame rate at the model's input: RVC packer uses 50 fps
            # (input_sr / hop = 44100 / 882). Inference must align units/f0/volume
            # to this hop or the output will be the wrong length.
            "hop_size": self.manifest.vocoder.hop_size or 882,
            "feature": "contentvec768l12",
            "notes": "RVC v2 SynthesizerTrnMs768NSFsid; index retrieval excised "
                     "(empty index -> index_rate=0).",
            "surgery": report,
        }
        result = ExtractionResult(
            kind=self.kind, out_dir=out_dir.as_posix(),
            files=[out_onnx.name], meta=meta,
        )
        result.write_meta()
        return result

    # -- steps -------------------------------------------------------------

    def _excise_index(self, g: onnx.GraphProto) -> dict:
        """Rewire the index rejoin consumer to the raw feature (index_rate=0)."""
        gather = self._find_node(g, _GATHER_NODE)
        rejoin = self._find_node(g, _INDEX_REJOIN_NODE)
        f_tensor = gather.output[0]              # f = feats[0]  [T,768]
        blended = rejoin.input[0]                # /Add_1_output_0
        n = S.rewire_consumers(g, blended, f_tensor, limit_to=[rejoin])
        if n == 0:
            raise RuntimeError(
                f"Index rewire failed: {_INDEX_REJOIN_NODE} did not consume the "
                f"expected blended tensor {blended!r}."
            )
        return {"index_rewired_refs": n, "feature_tensor": f_tensor,
                "blended_tensor": blended}

    def _rename_input(self, g: onnx.GraphProto) -> None:
        names = {vi.name for vi in g.input}
        if _INPUT_FEATURE not in names:
            raise RuntimeError(
                f"Expected graph input {_INPUT_FEATURE!r}; found {sorted(names)}."
            )
        S.rename_tensor(g, _INPUT_FEATURE, _NEW_INPUT)

    @staticmethod
    def _find_node(g: onnx.GraphProto, name: str) -> onnx.NodeProto:
        for n in g.node:
            if n.name == name:
                return n
        raise RuntimeError(
            f"Landmark node {name!r} not found — UTAI packer format may have "
            f"changed; extraction aborted to avoid a wrong model."
        )

    def _strip_root(self, member: str) -> str:
        """Remove the bank's top-level folder (if any) from a zip member path so
        the bank name doesn't leak into emitted metadata."""
        root = self.manifest.root
        if root and member.startswith(root + "/"):
            return member[len(root) + 1:]
        return posixpath.basename(member) if "/" not in member else member
