"""End-to-end test for DDSP-SVS extraction (weight-port + re-export).

Verifies on the anonymized ``sample-ddsp`` bank:

1. the extractor produces a single ONNX with I/O
   ``(cvec_units[768], f0, volume) → mel[128]``,
2. every *used* DDSP/velocity weight is ported bit-identically (the disguise's
   ``frontend.*`` weights are correctly ignored),
3. the exported ONNX runs in onnxruntime and yields a finite log-mel,
4. ONNX output matches the rebuilt PyTorch model (faithful export).

Negative case: the extractor's detector must not classify the legit bank as DDSP.
"""
from __future__ import annotations

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import numpy_helper

from ds2svc.voicebank.reader import VoicebankReader
from ds2svc.detect.signatures import detect
from ds2svc.extract.ddsp_svs import (
    DdspSvsExtractor, _strip_prefix, _prepare_state_dict, _infer_config, SvcDDSPOnnx,
)
from ds2svc.extract.vendored.ddsp_model import Unit2Wav
from conftest import bank_cases


def _case(bank_id: str):
    for c in bank_cases():
        if c.id == bank_id:
            return c
    pytest.skip(f"bank {bank_id} not in mapping")


@pytest.fixture(scope="module")
def extracted(tmp_path_factory):
    case = _case("sample-ddsp")
    for m in case.marks:
        if m.name == "skip":
            pytest.skip(m.kwargs.get("reason", "skipped"))
    _, zip_path, _ = case.values
    out_dir = tmp_path_factory.mktemp("ddsp")
    with VoicebankReader(zip_path) as vb:
        result = DdspSvsExtractor(vb, vb.manifest).extract(out_dir, steps=10)
        src_bytes = vb.read_member(vb.manifest.acoustic_member)
    return {"dir": out_dir, "onnx": out_dir / result.files[0],
            "result": result, "src_bytes": src_bytes}


def test_io_signature(extracted):
    so = ort.SessionOptions(); so.log_severity_level = 3
    sess = ort.InferenceSession(str(extracted["onnx"]), so, providers=["CPUExecutionProvider"])
    assert [i.name for i in sess.get_inputs()] == ["cvec_units", "f0", "volume"]
    assert sess.get_outputs()[0].name == "mel"


def test_weight_port_lossless(extracted):
    """Every used ddsp_model.* / velocity_fn.* weight ports bit-identically."""
    m = onnx.ModelProto(); m.ParseFromString(extracted["src_bytes"])
    init_dict, scalars = {}, {}
    for ini in m.graph.initializer:
        arr = numpy_helper.to_array(ini)
        name = _strip_prefix(ini.name)
        if not arr.shape and arr.ndim == 0:
            scalars[name] = float(arr.item())
        else:
            init_dict[name] = arr
    cfg = _infer_config(init_dict, scalars)
    model = Unit2Wav(
        cfg["sampling_rate"], cfg["block_size"], cfg["win_length"], cfg["n_unit"],
        cfg["n_spk"], cfg["use_norm"], cfg["use_attention"], cfg["use_pitch_aug"],
        cfg["out_dims"], cfg["n_aux_layers"], cfg["n_aux_chans"],
        cfg["n_layers_reflow"], cfg["n_chans"], cfg["f0_min"],
    )
    sd = _prepare_state_dict(init_dict)
    filt = {k: torch.from_numpy(v.copy()) for k, v in sd.items() if k in model.state_dict()}
    model.load_state_dict(filt, strict=False)
    ms = model.state_dict()

    checked = mismatched = 0
    for name, arr in init_dict.items():
        if not name.startswith(("ddsp_model.", "velocity_fn.")):
            continue
        key = "reflow_model." + name if name.startswith("velocity_fn.") else name
        if key in ms:
            checked += 1
            if ms[key].shape != arr.shape or not np.array_equal(ms[key].numpy(), arr):
                mismatched += 1
    assert checked > 100
    assert mismatched == 0

    # The discarded disguise weights must NOT be ported
    assert not any(k.startswith("frontend.") for k in ms)


def test_runs_and_finite(extracted):
    so = ort.SessionOptions(); so.log_severity_level = 3
    sess = ort.InferenceSession(str(extracted["onnx"]), so, providers=["CPUExecutionProvider"])
    T = 50
    rng = np.random.default_rng(3)
    feeds = {
        "cvec_units": (rng.standard_normal((1, T, 768)) * 0.1).astype(np.float32),
        "f0": np.full((1, T), 220.0, np.float32),
        "volume": np.full((1, T), 0.3, np.float32),
    }
    mel = sess.run(None, feeds)[0]
    assert mel.shape == (1, T, 128)
    assert np.isfinite(mel).all()
    # log-mel sanity: bounded range
    assert -20 < mel.min() and mel.max() < 10


def test_onnx_matches_torch(extracted):
    """Re-build the torch model from the same weights and compare outputs."""
    from torch.nn.utils import remove_weight_norm
    m = onnx.ModelProto(); m.ParseFromString(extracted["src_bytes"])
    init_dict, scalars = {}, {}
    for ini in m.graph.initializer:
        arr = numpy_helper.to_array(ini)
        name = _strip_prefix(ini.name)
        if not arr.shape and arr.ndim == 0:
            scalars[name] = float(arr.item())
        else:
            init_dict[name] = arr
    cfg = _infer_config(init_dict, scalars)
    model = Unit2Wav(
        cfg["sampling_rate"], cfg["block_size"], cfg["win_length"], cfg["n_unit"],
        cfg["n_spk"], cfg["use_norm"], cfg["use_attention"], cfg["use_pitch_aug"],
        cfg["out_dims"], cfg["n_aux_layers"], cfg["n_aux_chans"],
        cfg["n_layers_reflow"], cfg["n_chans"], cfg["f0_min"],
    ).eval()
    sd = _prepare_state_dict(init_dict)
    filt = {k: torch.from_numpy(v.copy()) for k, v in sd.items() if k in model.state_dict()}
    model.load_state_dict(filt, strict=False)
    for mod in [model.ddsp_model.unit2ctrl.dense_out,
                model.ddsp_model.unit2ctrl.stack[0], model.ddsp_model.unit2ctrl.stack[2],
                model.ddsp_model.unit2ctrl.stack2[0], model.ddsp_model.unit2ctrl.stack2[2]]:
        remove_weight_norm(mod)
    wrap = SvcDDSPOnnx(model, steps=10, t_start=0.0).eval()

    T = 40
    rng = np.random.default_rng(11)
    units = (rng.standard_normal((1, T, 768)) * 0.1).astype(np.float32)
    f0 = np.full((1, T), 196.0, np.float32)
    vol = np.full((1, T), 0.25, np.float32)
    with torch.no_grad():
        mel_torch = wrap(torch.from_numpy(units), torch.from_numpy(f0),
                         torch.from_numpy(vol)).numpy()

    so = ort.SessionOptions(); so.log_severity_level = 3
    sess = ort.InferenceSession(str(extracted["onnx"]), so, providers=["CPUExecutionProvider"])
    mel_onnx = sess.run(None, {"cvec_units": units, "f0": f0, "volume": vol})[0]

    assert np.abs(mel_torch - mel_onnx).max() < 1e-2


def test_detector_does_not_flag_legit_as_ddsp():
    case = _case("sample-legit")
    for m in case.marks:
        if m.name == "skip":
            pytest.skip(m.kwargs.get("reason", "skipped"))
    _, zip_path, _ = case.values
    with VoicebankReader(zip_path) as vb:
        report = detect(vb.manifest, vb)
        assert report.verdict.value != "ddsp_svs"
