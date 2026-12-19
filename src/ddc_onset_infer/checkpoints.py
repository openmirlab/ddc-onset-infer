"""Integrity + provenance for ddc_onset_infer's three bundled weight files.

These weights are bundled inside the package (not downloaded at runtime -- see
``config/checkpoints.toml`` and README's "Model weights" section for the size-based
exception), so this module's job is verification and reporting, not fetching. It is the
single owner of "where does weight file X live and what sha256 should it have": both
``verify_weights()`` and ``cache_info()`` resolve paths through the same ``weight_path()``
helper and read the same pinned digests from ``config/checkpoints.toml``, so a status query
can never drift from what the loaders actually load (constitution article 4's
shared-resolver rule).

Reads: hashlib · pathlib · tomllib · importlib.resources · .paths
"""

from __future__ import annotations

import hashlib
from importlib.resources import files
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

from .paths import WEIGHTS_DIR

_CONFIG_PACKAGE = "ddc_onset_infer.config"
_CONFIG_FILENAME = "checkpoints.toml"
_MODEL_KEY = "ddc_onset"


class ChecksumMismatchError(RuntimeError):
    """A bundled weight file's sha256 did not match the value pinned in checkpoints.toml."""


def _config_path() -> Path:
    return Path(str(files(_CONFIG_PACKAGE).joinpath(_CONFIG_FILENAME)))


def load_config() -> dict:
    """Parse and return the full checkpoints.toml document."""
    with _config_path().open("rb") as handle:
        return tomllib.load(handle)


def _files_table() -> list[dict]:
    return load_config()["models"][_MODEL_KEY]["files"]


def weight_path(relpath: str) -> Path:
    """Absolute path to one bundled weight file. The single owner of that mapping."""
    return WEIGHTS_DIR / relpath


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_fingerprint() -> dict[str, str]:
    """Return ``{relpath: sha256}`` for every bundled file, without touching disk.

    Reads only the pinned config -- useful for reporting checkpoint identity without paying
    to hash ~2.5MB of weights.
    """
    return {entry["path"]: entry["sha256"] for entry in _files_table()}


def load_bundled_state_dict(relpath: str) -> dict:
    """Verify one bundled weight file against its pinned sha256, then load its state dict.

    The three files are upstream's original bytes in torch's legacy (pre-1.6, non-zip)
    format, which torch 2.14+ refuses to read with ``weights_only=True``. Loading them with
    ``weights_only=False`` is safe only because the hash check below proves the bytes are
    exactly the reviewed upstream files, whose pickles reference nothing but
    ``collections.OrderedDict``, ``torch.FloatStorage`` and
    ``torch._utils._rebuild_tensor_v2``.

    :raises FileNotFoundError: if the file is missing.
    :raises ChecksumMismatchError: if its sha256 does not match checkpoints.toml.
    """
    expected = checkpoint_fingerprint()[relpath]
    path = weight_path(relpath)
    if not path.exists():
        raise FileNotFoundError(f"bundled weight {relpath!r} missing at {path} -- broken install?")
    actual = _sha256_of(path)
    if actual != expected:
        raise ChecksumMismatchError(
            f"bundled weight {relpath!r} sha256 mismatch: expected {expected}, "
            f"got {actual} -- the file was modified or corrupted."
        )
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)


def verify_weights() -> dict[str, Path]:
    """Hash every bundled weight file and check it against its pinned sha256.

    :return: ``{relpath: absolute_path}`` for all files, once every one has verified.
    :raises FileNotFoundError: if a bundled file is missing (a broken install).
    :raises ChecksumMismatchError: if any file's sha256 does not match checkpoints.toml.
    """
    resolved: dict[str, Path] = {}
    for entry in _files_table():
        relpath = entry["path"]
        path = weight_path(relpath)
        if not path.exists():
            raise FileNotFoundError(
                f"bundled weight {relpath!r} missing at {path} -- broken install?"
            )
        actual = _sha256_of(path)
        if actual != entry["sha256"]:
            raise ChecksumMismatchError(
                f"bundled weight {relpath!r} sha256 mismatch: expected {entry['sha256']}, "
                f"got {actual} -- the file was modified or corrupted."
            )
        resolved[relpath] = path
    return resolved


def cache_info() -> dict:
    """Report the bundled-weights location and per-file integrity metadata.

    Mirrors the ``cache_info()`` shape other openmirlab sessions expose, adapted for bundled
    (non-downloaded) weights: there is no cache directory to populate, so this reports the
    in-package ``weights/`` directory and, per file, its pinned sha256, expected size, role,
    on-disk presence, and whether the on-disk bytes currently match the pinned digest.
    """
    config = load_config()
    model = config["models"][_MODEL_KEY]
    entries = []
    for entry in model["files"]:
        path = weight_path(entry["path"])
        exists = path.exists()
        entries.append(
            {
                "path": entry["path"],
                "absolute_path": str(path),
                "sha256": entry["sha256"],
                "size": entry.get("size"),
                "role": entry.get("role"),
                "exists": exists,
                "verified": exists and _sha256_of(path) == entry["sha256"],
            }
        )
    return {
        "bundled": True,
        "weights_dir": str(WEIGHTS_DIR),
        "license": model.get("license"),
        "provenance": model.get("provenance"),
        "source_revision": model.get("source_revision"),
        "files": entries,
    }
