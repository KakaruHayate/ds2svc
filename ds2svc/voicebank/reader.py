"""Read an OpenUTAU/DiffSinger voicebank ZIP and resolve its model layout.

Key robustness rules (learned from real disguised banks):

* Archives vary: some wrap everything in a top-level folder, some are flat
  (``dsconfig.yaml`` at the root). We detect the common prefix.
* A bank contains several ``dsconfig.yaml`` files — one for the acoustic model
  and others under ``dsdur/`` ``dspitch/`` ``dsvariance/``. The *acoustic* one is
  the only config carrying an ``acoustic:`` key; we pick that.
* The ``acoustic`` and ``vocoder`` paths are resolved **relative to the yaml that
  names them**, because disguised banks relocate ONNX files freely.
"""
from __future__ import annotations

import posixpath
import zipfile
from pathlib import Path
from typing import Optional

import yaml

from .schema import BankManifest, VocoderManifest


class VoicebankError(RuntimeError):
    pass


class VoicebankReader:
    """Lazily reads a voicebank ``.zip`` and resolves its :class:`BankManifest`.

    Usage::

        with VoicebankReader("bank.zip") as vb:
            manifest = vb.manifest
            onnx_bytes = vb.read_member(manifest.acoustic_member)
    """

    def __init__(self, zip_path: str | Path):
        self.zip_path = Path(zip_path)
        if not self.zip_path.is_file():
            raise VoicebankError(f"Not a file: {self.zip_path}")
        self._zf: Optional[zipfile.ZipFile] = None
        self._names: list[str] = []
        self._manifest: Optional[BankManifest] = None

    # -- context manager ---------------------------------------------------

    def __enter__(self) -> "VoicebankReader":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def open(self) -> None:
        if self._zf is None:
            try:
                self._zf = zipfile.ZipFile(self.zip_path, "r")
            except zipfile.BadZipFile as e:
                raise VoicebankError(f"Corrupt or non-zip file: {self.zip_path} ({e})") from e
            # only real files, normalized to posix, skip dir entries & junk
            self._names = [
                n.replace("\\", "/")
                for n in self._zf.namelist()
                if not n.endswith("/") and "__MACOSX" not in n
            ]

    def close(self) -> None:
        if self._zf is not None:
            self._zf.close()
            self._zf = None

    # -- raw access --------------------------------------------------------

    @property
    def names(self) -> list[str]:
        self._ensure_open()
        return list(self._names)

    def read_member(self, member: str) -> bytes:
        """Read a single zip member's bytes (member path as stored in manifest)."""
        self._ensure_open()
        try:
            return self._zf.read(member)  # type: ignore[union-attr]
        except KeyError as e:
            raise VoicebankError(f"Member not found in zip: {member}") from e

    def extract_member(self, member: str, dest_dir: str | Path) -> Path:
        """Extract one member (e.g. a big .onnx) to ``dest_dir`` and return the path.

        Preserves only the basename — callers that need sibling files (external
        ONNX data) should use :meth:`extract_with_siblings`.
        """
        self._ensure_open()
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        out = dest_dir / posixpath.basename(member)
        out.write_bytes(self.read_member(member))
        return out

    def extract_with_siblings(self, member: str, dest_dir: str | Path) -> Path:
        """Extract ``member`` plus every other member in the same zip folder.

        ONNX models > 2 GB store weights in sibling ``.onnx.data`` files; keeping
        the whole folder together lets onnx/onnxruntime load them. Returns the
        path of the requested member.
        """
        self._ensure_open()
        dest_dir = Path(dest_dir)
        folder = posixpath.dirname(member)
        siblings = [n for n in self._names if posixpath.dirname(n) == folder]
        out_path = dest_dir / posixpath.basename(member)
        for sib in siblings:
            target = dest_dir / posixpath.basename(sib)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self.read_member(sib))
        return out_path

    # -- manifest resolution ----------------------------------------------

    @property
    def manifest(self) -> BankManifest:
        if self._manifest is None:
            self._manifest = self._resolve_manifest()
        return self._manifest

    def _resolve_manifest(self) -> BankManifest:
        self._ensure_open()
        dsconfigs = [n for n in self._names if posixpath.basename(n) == "dsconfig.yaml"]
        if not dsconfigs:
            raise VoicebankError(
                "No dsconfig.yaml found — not an OpenUTAU DiffSinger voicebank."
            )

        # The acoustic config is the dsconfig that declares an `acoustic:` key.
        # Prefer the shallowest such file (root-level over nested helpers).
        acoustic_cfgs: list[tuple[int, str, dict]] = []
        for member in dsconfigs:
            cfg = self._load_yaml(member)
            if isinstance(cfg, dict) and "acoustic" in cfg:
                depth = member.count("/")
                acoustic_cfgs.append((depth, member, cfg))
        if not acoustic_cfgs:
            raise VoicebankError(
                "Found dsconfig.yaml but none declare an 'acoustic' model."
            )
        acoustic_cfgs.sort(key=lambda t: t[0])
        _, ds_member, ds_cfg = acoustic_cfgs[0]

        root = self._common_root()
        acoustic_member = self._resolve_relative(ds_member, str(ds_cfg["acoustic"]))
        if acoustic_member is None:
            raise VoicebankError(
                f"acoustic ONNX '{ds_cfg.get('acoustic')}' referenced by "
                f"{ds_member} not found in archive."
            )

        vocoder = self._resolve_vocoder(ds_member, ds_cfg)

        return BankManifest(
            root=root,
            dsconfig_member=ds_member,
            config=ds_cfg,
            acoustic_member=acoustic_member,
            vocoder=vocoder,
        )

    def _resolve_vocoder(self, ds_member: str, ds_cfg: dict) -> Optional[VocoderManifest]:
        """Locate a packed vocoder via the acoustic dsconfig's ``vocoder:`` field.

        The field may be a *folder* (``dsvocoder``) containing ``vocoder.yaml``, or
        a bare vocoder *name* (host-provided, nothing packed). We only build a
        manifest when an actual ``vocoder.yaml`` + ONNX can be located.
        """
        voc_field = ds_cfg.get("vocoder")
        voc_yaml_member: Optional[str] = None

        if voc_field:
            # interpret as a folder relative to dsconfig and look for vocoder.yaml
            cand = self._resolve_relative(ds_member, f"{voc_field}/vocoder.yaml")
            if cand:
                voc_yaml_member = cand

        # fallback: any vocoder.yaml in the archive (banks sometimes mislabel)
        if voc_yaml_member is None:
            cands = [n for n in self._names if posixpath.basename(n) == "vocoder.yaml"]
            if len(cands) == 1:
                voc_yaml_member = cands[0]
            elif len(cands) > 1:
                # choose the one nearest the dsconfig folder
                base = posixpath.dirname(ds_member)
                cands.sort(key=lambda n: _path_distance(base, n))
                voc_yaml_member = cands[0]

        if voc_yaml_member is None:
            return None

        voc_cfg = self._load_yaml(voc_yaml_member)
        if not isinstance(voc_cfg, dict) or "model" not in voc_cfg:
            return None
        model_member = self._resolve_relative(voc_yaml_member, str(voc_cfg["model"]))
        if model_member is None:
            return None

        return VocoderManifest(
            yaml_member=voc_yaml_member,
            name=str(voc_cfg.get("name", "")),
            model_member=model_member,
            config=voc_cfg,
        )

    # -- helpers -----------------------------------------------------------

    def _resolve_relative(self, base_member: str, rel: str) -> Optional[str]:
        """Resolve ``rel`` (a path from inside a yaml) against ``base_member``'s dir.

        Tries, in order: normalized join against the yaml's folder, then a
        basename match anywhere in the archive (last-ditch, for relocated files).
        Returns the matching zip member or ``None``.
        """
        rel = rel.replace("\\", "/").lstrip("./")
        base_dir = posixpath.dirname(base_member)
        joined = posixpath.normpath(posixpath.join(base_dir, rel))
        if joined in self._names:
            return joined
        # some banks store paths already relative to the archive root
        if rel in self._names:
            return rel
        # last resort: unique basename match
        bn = posixpath.basename(rel)
        matches = [n for n in self._names if posixpath.basename(n) == bn]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            # prefer one under the same base dir subtree
            same = [m for m in matches if m.startswith(base_dir)]
            if len(same) == 1:
                return same[0]
        return None

    def _common_root(self) -> str:
        """Return the single top-level folder shared by all members, or ''."""
        tops = {n.split("/", 1)[0] for n in self._names if "/" in n}
        flat = any("/" not in n for n in self._names)
        if not flat and len(tops) == 1:
            return next(iter(tops))
        return ""

    def _load_yaml(self, member: str) -> dict:
        raw = self.read_member(member)
        try:
            return yaml.safe_load(raw.decode("utf-8")) or {}
        except (UnicodeDecodeError, yaml.YAMLError) as e:
            raise VoicebankError(f"Failed to parse YAML {member}: {e}") from e

    def _ensure_open(self) -> None:
        if self._zf is None:
            raise VoicebankError("Reader is not open. Use `with VoicebankReader(...)`.")


def _path_distance(base_dir: str, member: str) -> int:
    """Rough distance metric: how far ``member`` is from ``base_dir`` in the tree."""
    a = base_dir.split("/") if base_dir else []
    b = posixpath.dirname(member).split("/") if posixpath.dirname(member) else []
    i = 0
    while i < len(a) and i < len(b) and a[i] == b[i]:
        i += 1
    return (len(a) - i) + (len(b) - i)
