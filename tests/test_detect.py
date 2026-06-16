"""Detection gate: each anonymized bank must classify correctly."""
from __future__ import annotations

import pytest

from ds2svc.detect.signatures import detect_zip
from ds2svc.voicebank.reader import VoicebankReader
from conftest import bank_cases


@pytest.mark.parametrize("bank_id, zip_path, expected", bank_cases())
def test_verdict(bank_id, zip_path, expected):
    report = detect_zip(zip_path)
    assert report.verdict.value == expected, (
        f"{bank_id}: expected {expected}, got {report.verdict.value}\n"
        + report.summary()
    )


@pytest.mark.parametrize("bank_id, zip_path, expected", bank_cases())
def test_disguised_flag(bank_id, zip_path, expected):
    report = detect_zip(zip_path)
    assert report.is_disguised == (expected != "legit")


@pytest.mark.parametrize("bank_id, zip_path, expected", bank_cases())
def test_manifest_resolves(bank_id, zip_path, expected):
    with VoicebankReader(zip_path) as vb:
        m = vb.manifest
        assert m.acoustic_member in vb.names
        if m.vocoder is not None:
            assert m.vocoder.model_member in vb.names
