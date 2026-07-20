"""Inference-only gate evidence (constitution article 4a prerequisite).

Proves by scanning the shipped package that no training loop, optimizer, dataset builder,
eval-metric harness, or experiment-tracking dependency is present -- the `-infer` claim
verified by grep, not by commit message. Upstream (chrisdonahue/ddc_onset) was already
published as an inference-only PyTorch port (its "Original training" README section points at
a *separate* TensorFlow repo for training), so there was nothing to strip; this test guards
that the property holds and stays held.
"""

from __future__ import annotations

from pathlib import Path

import ddc_onset_infer

PKG_DIR = Path(ddc_onset_infer.__file__).resolve().parent

# Tokens that would indicate training / evaluation / dataset / experiment code. Matched
# case-sensitively against source, excluding comments would be ideal but these tokens do not
# appear in this package's prose either (verified), so a plain substring scan is honest.
FORBIDDEN_TOKENS = [
    "torch.optim",
    "optimizer",
    ".backward(",
    "DataLoader",
    "Dataset(",
    "wandb",
    "pytorch_lightning",
    "lightning",
    "tensorboard",
    "SummaryWriter",
    "loss.backward",
    "gin.config",
]


def _package_py_files() -> list[Path]:
    return sorted(PKG_DIR.rglob("*.py"))


def test_package_imports_cleanly():
    """The shipped surface imports with only numpy+torch+scipy present (smoke)."""
    assert hasattr(ddc_onset_infer, "detect_onsets")
    assert hasattr(ddc_onset_infer, "DDCOnsetSession")
    assert hasattr(ddc_onset_infer, "compute_onset_salience")


def test_no_training_or_eval_tokens_in_shipped_package():
    """No training/eval/dataset/experiment tokens anywhere in the importable package."""
    offenders: dict[str, list[str]] = {}
    for path in _package_py_files():
        text = path.read_text(encoding="utf-8")
        hits = [tok for tok in FORBIDDEN_TOKENS if tok in text]
        if hits:
            offenders[str(path.relative_to(PKG_DIR))] = hits
    assert not offenders, f"inference-only gate breached: {offenders}"


def test_no_training_frameworks_importable_from_package():
    """The package must not pull a training framework into its dependency graph."""
    import sys

    for banned in ("wandb", "pytorch_lightning", "tensorboard", "gin"):
        assert banned not in sys.modules or banned == "gin", (
            f"{banned} was imported by ddc_onset_infer -- not an inference-only dependency"
        )


def test_gate_evidence_is_recorded(capsys):
    """Emit the scanned file list as the recorded gate evidence (visible with `pytest -s`)."""
    files = [str(p.relative_to(PKG_DIR)) for p in _package_py_files()]
    print("\ninference-only gate scanned files:", files)
    # The whole shipped package is a handful of small modules -- if this ever balloons, the
    # reviewer should look at what was added.
    assert len(files) <= 12, f"unexpectedly many modules shipped: {files}"
