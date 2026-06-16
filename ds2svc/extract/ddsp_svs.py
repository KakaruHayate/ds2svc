"""DDSP-SVS extraction via weight-port + PyTorch re-export.

The disguised acoustic graph fuses a DiffSinger ``fs2`` (token→unit encoder)
disguise *in front of* a genuine DDSP-SVC ``Unit2Wav``. We strip the ONNX
weights out of the fused model and load them into a fresh ``Unit2Wav`` to
re-export as a single clean ONNX ``(cvec_units[768], f0, volume) → mel[128]``
with the ReFlow loop baked in.

``onnxslim`` is applied after export to reduce size.
"""
from __future__ import annotations

import posixpath
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn

from .base import Extractor, ExtractionResult
from .vendored.ddsp_model import Unit2Wav
from .vendored.reflow import RectifiedFlow, LYNXNet2

PREFIX = "backend_mel.backend."


def _strip_prefix(name: str) -> str:
    """Strip the unified exporter's ``backend_mel.backend.`` prefix from a weight name."""
    if name.startswith(PREFIX):
        return name[len(PREFIX):]
    return name.replace("/", ".")


def _read_onnx_weights(raw: bytes):
    """Yield ``(stripped_name, ndarray)`` from a serialised ONNX model.

    Strips the exporter prefix so names match ``Unit2Wav`` PyTorch conventions.
    """
    model = onnx.ModelProto()
    model.ParseFromString(raw)
    for ini in model.graph.initializer:
        arr = numpy_helper.to_array(ini)
        yield _strip_prefix(ini.name), arr


def _prepare_state_dict(inits: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Prepare ported weights for ``load_state_dict``.

    1. ``reflow_model.`` prefix to ``velocity_fn.*`` keys
       (``model.reflow_model.velocity_fn.residual_layers...``).
    2. Do NOT merge ``weight_g`` + ``weight_v`` — the PyTorch ``weight_norm``
       module keeps them as separate params and expects both.
    """
    out: dict[str, np.ndarray] = {}
    for k, v in inits.items():
        # velocity_fn entries live under reflow_model in Unit2Wav
        if k.startswith("velocity_fn."):
            k = "reflow_model." + k
        out[k] = v.astype(np.float32) if v.dtype != np.float32 else v
    return out


def _infer_config(inits: dict[str, np.ndarray], scalars: dict[str, float]) -> dict:
    """Infer ``Unit2Wav`` constructor args from initializer names + shapes.

    Parameters that cannot be inferred get safe defaults; the caller must verify.
    """
    def shape(k):
        return list(inits[k].shape) if k in inits else None

    cfg: dict = {}

    # ── CombSubSuperFast / Unit2Control ──
    vol_w = shape("ddsp_model.unit2ctrl.volume_embed.weight")
    if vol_w: cfg["dim_model"] = vol_w[0]
    dense_v = shape("ddsp_model.unit2ctrl.dense_out.weight") or \
              shape("ddsp_model.unit2ctrl.dense_out.weight_v")
    if dense_v:
        n_out = dense_v[0]
        cfg["win_length"] = (n_out // 4 - 1) * 2
    dec_layers = sum(1 for k in inits if "unit2ctrl.decoder.encoder_layers." in k
                     and k.endswith(".net.0.weight"))
    cfg["n_aux_layers"] = dec_layers or 6
    stack_0_v = shape("ddsp_model.unit2ctrl.stack.0.weight") or \
                shape("ddsp_model.unit2ctrl.stack.0.weight_v")
    if stack_0_v: cfg["n_unit"] = stack_0_v[1]

    # ── LYNXNet2 ──
    inp_w = shape("velocity_fn.input_projection.weight")
    if inp_w:
        cfg["n_chans"] = inp_w[0]
        cfg["out_dims"] = inp_w[1]
    cond_w = shape("velocity_fn.conditioner_projection.weight")
    if cond_w: cfg["dim_cond"] = cond_w[1]
    res_layers = sum(1 for k in inits if "velocity_fn.residual_layers." in k
                     and k.endswith(".net.0.weight"))
    cfg["n_layers_reflow"] = res_layers or 6

    # ── defaults ──
    cfg.setdefault("n_unit", 768)
    cfg.setdefault("n_spk", 1)
    cfg.setdefault("n_aux_layers", 6)
    cfg.setdefault("n_aux_chans", 512)
    cfg.setdefault("dim_model", 512)
    cfg.setdefault("win_length", 2048)
    cfg.setdefault("out_dims", 128)
    cfg.setdefault("dim_cond", 128)
    cfg.setdefault("n_chans", 1024)
    cfg.setdefault("n_layers_reflow", 6)
    cfg.setdefault("n_aux_chans", cfg["dim_model"])
    cfg["f0_min"] = 65
    cfg["use_norm"] = True  # Conformer uses LayerNorm (ONNX has net.0.weight)
    cfg["use_attention"] = False
    cfg["use_pitch_aug"] = False

    # ── scalars from ONNX buffer tensors ──
    for key, fallback in [("ddsp_model.sampling_rate", 44100), ("ddsp_model.block_size", 512)]:
        if key in scalars:
            cfg["sampling_rate" if "sampling" in key else "block_size"] = int(scalars[key])
        else:
            cfg["sampling_rate" if "sampling" in key else "block_size"] = fallback
    if "sampling_rate" not in cfg: cfg["sampling_rate"] = 44100
    if "block_size" not in cfg: cfg["block_size"] = 512

    return cfg


# ── Reflow loop wrappers (baked Euler loop) ─────────────────────────────────

class ReflowLoopONNX(nn.Module):
    """Euler ODE loop unrolled via static ``for`` (gets unrolled by TorchScript)."""

    def __init__(self, velocity_fn, *, t_start: float = 0.0, steps: int = 20,
                 spec_min: float = -12.0, spec_max: float = 2.0):
        super().__init__()
        self.velocity_fn = velocity_fn
        self.t_start = t_start
        self.steps = steps
        self.spec_min = spec_min
        self.spec_max = spec_max

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        dt = (1.0 - self.t_start) / self.steps
        for i in range(self.steps):
            t = torch.full((x.size(0), 1), (self.t_start + i * dt) * 1000.0, dtype=torch.long)
            x = x + self.velocity_fn(x, t, cond) * dt
        x = (x + 1.0) / 2.0 * (self.spec_max - self.spec_min) + self.spec_min
        # x is [B, 1, 128, T]; drop the feature axis → [B, 128, T]
        return x[:, 0]


class SvcDDSPOnnx(nn.Module):
    """Single ONNX: ``(cvec_units[768], f0, volume) → mel[128]``.

    Wraps the DDSP encoder + normalise + ReFlow Euler denoise + denormalise.
    Static helpers (mel2ph=arange, noise=zeros) are baked into the graph.
    """

    def __init__(self, unit2wav: Unit2Wav, *, steps: int = 20, t_start: float = 0.0,
                 spec_min: float = -12.0, spec_max: float = 2.0):
        super().__init__()
        self.ddsp_model = unit2wav.ddsp_model
        self.velocity_fn = unit2wav.reflow_model.velocity_fn
        self.reflow_loop = ReflowLoopONNX(self.velocity_fn, t_start=t_start, steps=steps,
                                          spec_min=spec_min, spec_max=spec_max)
        self.bs = unit2wav.block_size

    def forward(self, cvec_units: torch.Tensor, f0: torch.Tensor,
                volume: torch.Tensor) -> torch.Tensor:
        T = cvec_units.shape[1]
        mel2ph = torch.arange(T, device=cvec_units.device, dtype=torch.long).unsqueeze(0)
        noise = torch.zeros(1, T * self.bs, device=cvec_units.device)
        # ddsp_model returns (x_raw[1,1,128,T], ddsp_mel[1,128,T]).
        # ddsp_mel is already [B, n_mels, T] = the conditioning format LYNXNet2
        # expects (it transposes internally), so pass it straight through.
        x_raw, ddsp_mel = self.ddsp_model(cvec_units, mel2ph, f0, volume, g=None, noise=noise)
        mel = self.reflow_loop(x_raw, ddsp_mel)
        # mel comes back [1, 128, T]; expose as [1, T, 128] for downstream HiFi-GAN
        return mel.transpose(1, 2)


# ── Extractor ───────────────────────────────────────────────────────────────

class DdspSvsExtractor(Extractor):
    kind = "ddsp_svs"

    def extract(self, out_dir: str | Path, *, steps: int = 20,
                t_start: float = 0.0, f0_min: int = 65) -> ExtractionResult:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Read source ONNX + build name→array dict
        raw = self.reader.read_member(self.manifest.acoustic_member)
        init_dict: dict[str, np.ndarray] = {}
        scalars: dict[str, float] = {}
        for name, arr in _read_onnx_weights(raw):
            if not arr.shape and arr.ndim == 0:
                scalars[name] = float(arr.item())
            else:
                init_dict[name] = arr

        # 2. Infer config from shapes
        cfg = _infer_config(init_dict, scalars)
        cfg["f0_min"] = f0_min

        # 3. Prepare state dict (add reflow_model prefix, keep g/v separate)
        state_dict = _prepare_state_dict(init_dict)

        # 4. Build Unit2Wav, load ported weights
        device = torch.device("cpu")
        model = Unit2Wav(
            cfg["sampling_rate"], cfg["block_size"], cfg["win_length"],
            cfg["n_unit"], cfg["n_spk"], cfg["use_norm"], cfg["use_attention"],
            cfg["use_pitch_aug"], cfg["out_dims"], cfg["n_aux_layers"],
            cfg["n_aux_chans"], cfg["n_layers_reflow"], cfg["n_chans"],
            cfg["f0_min"],
        ).eval().to(device)

        model_keys = set(model.state_dict().keys())
        filtered = {k: torch.from_numpy(v) for k, v in state_dict.items() if k in model_keys}
        missing = model_keys - set(state_dict.keys())
        unmatched = sorted(set(state_dict.keys()) - model_keys)[:20]
        print(f"  loading {len(filtered)}/{len(model_keys)} params  "
              f"(missing={len(missing)}, unmatched_ignored={len(unmatched)})")
        model.load_state_dict(filtered, strict=False)

        # Remove weight_norm on control modules so merged-weights export cleanly
        from torch.nn.utils import remove_weight_norm
        remove_weight_norm(model.ddsp_model.unit2ctrl.dense_out)
        remove_weight_norm(model.ddsp_model.unit2ctrl.stack[0])
        remove_weight_norm(model.ddsp_model.unit2ctrl.stack[2])
        remove_weight_norm(model.ddsp_model.unit2ctrl.stack2[0])
        remove_weight_norm(model.ddsp_model.unit2ctrl.stack2[2])

        # 5. Build wrapper + export
        wrapper = SvcDDSPOnnx(model, steps=steps, t_start=t_start).eval().to(device)
        T = 25
        dummy = (torch.randn(1, T, cfg["n_unit"]),
                 torch.full((1, T), 220.0),
                 torch.full((1, T), 0.2))
        out_onnx = out_dir / "svc_ddsp.onnx"
        torch.onnx.export(
            wrapper, dummy, out_onnx.as_posix(),
            input_names=["cvec_units", "f0", "volume"],
            output_names=["mel"],
            dynamic_axes={
                "cvec_units": {1: "n_frames"}, "f0": {1: "n_frames"},
                "volume": {1: "n_frames"}, "mel": {1: "n_frames"},
            },
            opset_version=18, do_constant_folding=False,
        )

        # 6. Simplify with onnxslim if available (best-effort; the unslimmed
        #    model is already valid, so any slim failure is non-fatal).
        slimmed_ok = False
        try:
            import onnxslim
            onnxslim.slim(out_onnx.as_posix(), output_model=str(out_onnx))
            slimmed_ok = True
        except Exception as e:  # noqa: BLE001 - slim is optional
            print(f"  onnxslim skipped ({type(e).__name__}); keeping unslimmed model")

        meta = {
            "source_member": self._strip_root(self.manifest.acoustic_member),
            "inferred_config": cfg,
            "inputs": {"cvec_units": [1, "n_frames", 768], "f0": [1, "n_frames"],
                       "volume": [1, "n_frames"]},
            "outputs": {"mel": [1, "n_frames", 128]},
            "output_sample_rate": cfg["sampling_rate"],
            "hop_size": cfg["block_size"],
            "reflow_steps": steps,
            "reflow_t_start": t_start,
            "feature": "contentvec768l12",
            "weight_port": {"matched": len(filtered), "missing": len(missing),
                            "unmatched_shown": unmatched},
            "onnxslim": slimmed_ok,
        }
        result = ExtractionResult(kind=self.kind, out_dir=out_dir.as_posix(),
                                  files=[out_onnx.name], meta=meta)
        result.write_meta()
        return result

    def _strip_root(self, member: str) -> str:
        """Redact the source path for emitted metadata.

        DDSP-SVS banks often name the payload after the voicebank itself
        (``assets/<BankName>.onnx``), so we keep only the parent folder structure
        and replace the basename with a generic ``acoustic.onnx`` placeholder —
        the bank name never lands in shareable metadata.
        """
        root = self.manifest.root
        rel = member[len(root) + 1:] if root and member.startswith(root + "/") else member
        parent = posixpath.dirname(rel)
        return f"{parent}/acoustic.onnx" if parent else "acoustic.onnx"
