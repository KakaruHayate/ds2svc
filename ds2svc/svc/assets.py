"""Asset (model-weight) resolution + on-demand download.

Weights live under ``assets/`` (gitignored) and are fetched on first use from
HuggingFace. ContentVec is loaded straight from the Hub by ``transformers``;
rmvpe needs an explicit checkpoint download.

Environment override: set ``DS2SVC_ASSETS`` to point the cache elsewhere.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


def assets_root() -> Path:
    root = os.environ.get("DS2SVC_ASSETS")
    if root:
        return Path(root)
    # default: <repo>/assets
    return Path(__file__).resolve().parents[2] / "assets"


def _hf_download(repo_id: str, filename: str, subdir: str) -> Path:
    """Download a single file from a HF repo into ``assets/<subdir>/``."""
    from huggingface_hub import hf_hub_download
    dest_dir = assets_root() / subdir
    dest_dir.mkdir(parents=True, exist_ok=True)
    local = hf_hub_download(repo_id=repo_id, filename=filename,
                            local_dir=dest_dir.as_posix())
    return Path(local)


# ── ContentVec ──────────────────────────────────────────────────────────────
# lengyue233/content-vec-best ships a transformers-format HubertModel; we let
# transformers handle caching via from_pretrained(repo_id).
CONTENTVEC_REPO = "lengyue233/content-vec-best"


def contentvec_repo() -> str:
    """Return a from_pretrained-compatible ref (local dir if present, else Hub id)."""
    local = assets_root() / "contentvec" / "content-vec-best"
    if (local / "config.json").exists():
        return local.as_posix()
    return CONTENTVEC_REPO


# ── rmvpe ───────────────────────────────────────────────────────────────────
# The canonical rmvpe checkpoint is distributed in several mirrors; we pull the
# widely-used one and cache as assets/rmvpe/model.pt.
RMVPE_REPO = "lj1995/VoiceConversionWebUI"
RMVPE_FILE = "rmvpe.pt"


def rmvpe_checkpoint(download: bool = True) -> Optional[Path]:
    dest = assets_root() / "rmvpe" / "model.pt"
    if dest.exists():
        return dest
    # accept a few common filenames if user placed them manually
    for alt in ("rmvpe.pt", "model.pt"):
        cand = assets_root() / "rmvpe" / alt
        if cand.exists():
            return cand
    if not download:
        return None
    p = _hf_download(RMVPE_REPO, RMVPE_FILE, "rmvpe")
    target = assets_root() / "rmvpe" / "model.pt"
    if Path(p) != target:
        target.write_bytes(Path(p).read_bytes())
    return target


# ── pc-nsf-hifigan ──────────────────────────────────────────────────────────
# Two backends: DiffSinger PyTorch (preferred) and ONNX (fallback).
# The PyTorch ckpt ships with DiffSinger checkpoints; the ONNX is extracted
# from a legitimate bank's dsvocoder/.

def pc_nsf_hifigan_torch() -> Optional[Path]:
    """Path to the PyTorch checkpoint (model.ckpt + config.json), or None."""
    ckpt = assets_root() / "pc_nsf_hifigan" / "model.ckpt"
    cfg = assets_root() / "pc_nsf_hifigan" / "config.json"
    if ckpt.exists() and cfg.exists():
        return ckpt
    return None


def pc_nsf_hifigan_onnx(download: bool = False) -> Optional[Path]:
    dest = assets_root() / "pc_nsf_hifigan" / "model.onnx"
    if dest.exists():
        return dest
    for cand in (assets_root() / "pc_nsf_hifigan").glob("*.onnx"):
        return cand
    return None
