"""Lightweight ONNX graph probing for detection (no weights loaded).

Everything here works on the *graph structure only* — we call
``onnx.load(..., load_external_data=False)`` so even multi-GB models are cheap to
inspect. The probe summarizes:

* op-type histogram,
* node-name *module scopes* (PyTorch export embeds the module hierarchy in node
  names like ``/net_g/flow/...`` or ``/ddsp_model/unit2ctrl/...``),
* graph inputs/outputs (names + dtypes + symbolic shapes),
* notable initializer channel dims.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Optional

import onnx
from onnx import TensorProto

_ELEM = {v: k for k, v in TensorProto.DataType.items()}

# ONNX ops that *can* indicate DSP, but are NOT sufficient alone — DiffSinger's
# own diffusion sinusoidal embeddings emit Sin/Cos/CumSum/RandomNormalLike too.
# `STFT` is the one that meaningfully separates DDSP vocoders from legit acoustics.
DSP_OPS = {
    "STFT", "DFT", "Sin", "Cos", "CumSum", "Mod",
    "RandomNormalLike", "RandomNormal", "RandomUniformLike",
}


@dataclass
class TensorInfo:
    name: str
    dtype: str
    shape: tuple


@dataclass
class OnnxProbe:
    """Structural summary of one ONNX graph."""

    producer: str
    opset: dict
    inputs: list[TensorInfo]
    outputs: list[TensorInfo]
    op_counts: dict[str, int]
    scopes: dict[str, int]
    """depth-2 node-name scopes -> node count (e.g. ``net_g/flow``)."""
    scope_blob: str = field(repr=False, default="")
    """lower-cased newline-joined haystack of node names + init names for keyword search."""
    init_dims: dict[int, int] = field(default_factory=dict)
    n_nodes: int = 0

    # -- query helpers -----------------------------------------------------

    def has_op(self, op_type: str) -> bool:
        return self.op_counts.get(op_type, 0) > 0

    def op(self, op_type: str) -> int:
        return self.op_counts.get(op_type, 0)

    def has_scope(self, *fragments: str) -> bool:
        """True if any node-name scope contains *all* given fragments (AND)."""
        keys = "\n".join(self.scopes.keys()).lower()
        return all(f.lower() in keys for f in fragments)

    def scope_hit(self, fragment: str) -> bool:
        """True if any node name / initializer name contains ``fragment``."""
        return fragment.lower() in self.scope_blob

    def output_last_dim(self) -> Optional[object]:
        if self.outputs and self.outputs[0].shape:
            return self.outputs[0].shape[-1]
        return None


def _tensor_info(vi) -> TensorInfo:
    t = vi.type.tensor_type
    dims = []
    for d in t.shape.dim:
        if d.dim_param:
            dims.append(d.dim_param)
        elif d.HasField("dim_value"):
            dims.append(d.dim_value)
        else:
            dims.append("?")
    return TensorInfo(name=vi.name, dtype=_ELEM.get(t.elem_type, str(t.elem_type)),
                      shape=tuple(dims))


def probe_bytes(data: bytes) -> OnnxProbe:
    """Probe an ONNX model from raw bytes (graph structure only).

    We parse the protobuf directly and never call ``load_external_data`` — the
    detector only needs node names, op types, I/O and initializer *dims*, none of
    which require the (potentially multi-GB) weight tensors to be materialized.
    """
    model = onnx.ModelProto()
    model.ParseFromString(data)
    return probe_model(model)


def probe_model(model: onnx.ModelProto) -> OnnxProbe:
    g = model.graph

    op_counts = collections.Counter(n.op_type for n in g.node)

    scopes: collections.Counter = collections.Counter()
    name_parts: list[str] = []
    for n in g.node:
        name_parts.append(n.name.lower())
        parts = [p for p in n.name.split("/") if p]
        if parts:
            scopes["/".join(parts[:2])] += 1

    init_dims: collections.Counter = collections.Counter()
    for ini in g.initializer:
        name_parts.append(ini.name.lower())
        for d in ini.dims:
            if d in (109, 128, 192, 256, 512, 513, 768, 1024):
                init_dims[d] += 1

    opset = {(i.domain or "ai.onnx"): i.version for i in model.opset_import}

    return OnnxProbe(
        producer=f"{model.producer_name} {model.producer_version}".strip(),
        opset=opset,
        inputs=[_tensor_info(v) for v in g.input],
        outputs=[_tensor_info(v) for v in g.output],
        op_counts=dict(op_counts),
        scopes=dict(scopes),
        scope_blob="\n".join(name_parts),
        init_dims=dict(init_dims),
        n_nodes=len(g.node),
    )
