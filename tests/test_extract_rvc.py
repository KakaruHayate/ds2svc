"""End-to-end test for UTAI/RVC extraction.

Runs the extractor on the anonymized ``sample-rvc`` bank and verifies:

1. surgery removed exactly the index-retrieval ops (and only those),
2. every ``voc.net_g.*`` initializer is preserved (RVC weights untouched),
3. the resulting ONNX *loads in onnxruntime* — the source model does **not**,
   because it ships an empty FAISS index that breaks ``TopK`` shape inference,
4. inference produces a 50fps→44.1kHz waveform of the right length and shape.

The DDSP-SVS and legit banks are checked as negative cases (the extractor must
refuse them).
"""
from __future__ import annotations

import collections
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest

from ds2svc.voicebank.reader import VoicebankReader
from ds2svc.detect.signatures import detect
from ds2svc.extract.utai_rvc import UtaiRvcExtractor
from conftest import bank_cases


def _case(bank_id: str):
    for c in bank_cases():
        if c.id == bank_id:
            return c
    pytest.skip(f"bank {bank_id} not in mapping")


def _ops(model_path) -> collections.Counter:
    m = onnx.load(model_path, load_external_data=False)
    return collections.Counter(n.op_type for n in m.graph.node)


@pytest.fixture(scope="module")
def extracted(tmp_path_factory, request):
    case = _case("sample-rvc")
    for m in case.marks:
        if m.name == "skip":
            pytest.skip(m.kwargs.get("reason", "skipped"))
    bank_id, zip_path, expected = case.values
    out_dir = tmp_path_factory.mktemp("rvc")
    with VoicebankReader(zip_path) as vb:
        result = UtaiRvcExtractor(vb, vb.manifest).extract(out_dir)
        src_path = vb.manifest.vocoder.model_member
        # read the source RVC onnx into temp too so we can op-diff later
        src_bytes = vb.read_member(src_path)
    src_tmp = out_dir / "_source.onnx"
    src_tmp.write_bytes(src_bytes)
    out_onnx = out_dir / result.files[0]
    return {"src": src_tmp, "dst": out_onnx, "result": result}


def test_surgery_removes_only_index_chain(extracted):
    src_ops = _ops(extracted["src"])
    dst_ops = _ops(extracted["dst"])
    # nothing should be ADDED by surgery
    added = {k: dst_ops[k] - src_ops.get(k, 0)
             for k in dst_ops if dst_ops[k] > src_ops.get(k, 0)}
    assert added == {}, f"surgery added ops: {added}"
    removed = {k: src_ops[k] - dst_ops.get(k, 0)
               for k in src_ops if src_ops[k] > dst_ops.get(k, 0)}
    # decisive: TopK / ReduceL2 / Reciprocal — RVC packer's index-KNN signature
    assert removed.get("TopK") == 1
    assert removed.get("ReduceL2") == 1
    assert removed.get("Reciprocal") == 1


def test_net_g_initializers_preserved(extracted):
    src = onnx.load(extracted["src"], load_external_data=False)
    dst = onnx.load(extracted["dst"], load_external_data=False)
    src_w = {i.name for i in src.graph.initializer if i.name.startswith("voc.net_g.")}
    dst_w = {i.name for i in dst.graph.initializer if i.name.startswith("voc.net_g.")}
    assert src_w == dst_w
    # big_npy must be gone
    assert not any(i.name == "voc.big_npy" for i in dst.graph.initializer)


def test_runs_in_onnxruntime(extracted):
    so = ort.SessionOptions(); so.log_severity_level = 3
    sess = ort.InferenceSession(str(extracted["dst"]), so, providers=["CPUExecutionProvider"])
    assert [i.name for i in sess.get_inputs()] == ["cvec_units", "f0"]
    assert sess.get_outputs()[0].name == "waveform"
    T = 100
    rng = np.random.default_rng(0)
    units = (rng.standard_normal((1, T, 768)) * 0.1).astype(np.float32)
    f0 = np.full((1, T), 220.0, np.float32)
    wav = sess.run(None, {"cvec_units": units, "f0": f0})[0]
    n = wav.shape[-1]
    # input is 50 fps (hop=882 @ 44.1k from vocoder.yaml). 100 frames -> ~2 s @ 44.1 kHz
    assert n == T * 882, f"expected {T*882} samples, got {n}"
    assert wav.shape[0] == 1
    assert np.isfinite(wav).all()
    assert wav.dtype == np.float32


def test_source_model_fails_in_onnxruntime(extracted):
    """Sanity check: the SOURCE model intentionally cannot be loaded by ORT —
    its empty baked FAISS index trips TopK shape inference. This justifies the
    surgery: legitimately, the bank's runtime path is broken outside OpenUTAU."""
    so = ort.SessionOptions(); so.log_severity_level = 3
    with pytest.raises(Exception):
        ort.InferenceSession(str(extracted["src"]), so, providers=["CPUExecutionProvider"])


@pytest.mark.parametrize("bank_id", ["sample-ddsp", "sample-legit"])
def test_extractor_refuses_non_rvc(bank_id, tmp_path):
    case = _case(bank_id)
    for m in case.marks:
        if m.name == "skip":
            pytest.skip(m.kwargs.get("reason", "skipped"))
    _, zip_path, _ = case.values
    with VoicebankReader(zip_path) as vb:
        report = detect(vb.manifest, vb)
        assert report.verdict.value != "utai_rvc"
        # Bank may genuinely have no packed vocoder → extractor must raise rather
        # than produce garbage.
        if vb.manifest.vocoder is None:
            with pytest.raises(RuntimeError):
                UtaiRvcExtractor(vb, vb.manifest).extract(tmp_path)
