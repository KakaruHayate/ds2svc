"""Shared pytest fixtures.

Real voicebank archives are private. Tests reference them by *anonymized IDs*
(``sample-rvc`` / ``sample-ddsp`` / ``sample-legit``) resolved through a
gitignored mapping file ``tests/fixtures/local_banks.json`` (copy from
``local_banks.example.json``). When the mapping or a zip is missing, the
dependent tests are skipped rather than failing.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

_FIXDIR = Path(__file__).parent / "fixtures"
_MAPPING = _FIXDIR / "local_banks.json"


def _load_banks() -> dict:
    if not _MAPPING.exists():
        return {}
    data = json.loads(_MAPPING.read_text(encoding="utf-8"))
    return data.get("banks", {})


def pytest_addoption(parser):  # noqa: D401
    parser.addoption("--bank", default=None, help="only run a single anonymized bank id")


@pytest.fixture(scope="session")
def banks() -> dict:
    b = _load_banks()
    if not b:
        pytest.skip(f"no local bank mapping at {_MAPPING} (copy local_banks.example.json)")
    return b


def bank_cases() -> list:
    """Parametrization list of (bank_id, zip_path, expected_verdict), skipping
    any whose archive is absent on this machine."""
    cases = []
    for bid, info in _load_banks().items():
        zp = Path(info["zip"])
        marks = [] if zp.is_file() else [pytest.mark.skip(reason=f"missing {zp}")]
        cases.append(pytest.param(bid, str(zp), info["expect"], id=bid, marks=marks))
    return cases
