"""Weight integrity + provenance (constitution article 4).

The three weights are bundled, so these tests hash the shipped bytes against the pinned
sha256 values in config/checkpoints.toml and check the reporting surface.
"""

from __future__ import annotations

import pytest

from ddc_onset_infer import checkpoints


def test_verify_weights_passes_on_bundled_files():
    resolved = checkpoints.verify_weights()
    assert set(resolved) == {
        "placement_cnn_ckpt_56000.bin",
        "spectrogram_extractor.bin",
        "spectrogram_normalizer.bin",
    }
    for path in resolved.values():
        assert path.exists()


def test_fingerprint_matches_config_without_touching_disk():
    fp = checkpoints.checkpoint_fingerprint()
    assert fp["placement_cnn_ckpt_56000.bin"].startswith("e4de4a84")
    assert len(fp) == 3
    for digest in fp.values():
        assert len(digest) == 64


def test_cache_info_reports_bundled_and_verified():
    info = checkpoints.cache_info()
    assert info["bundled"] is True
    assert info["license"] == "MIT"
    assert "chrisdonahue/ddc_onset" in info["provenance"]
    assert len(info["files"]) == 3
    for entry in info["files"]:
        assert entry["exists"] is True
        assert entry["verified"] is True
        assert entry["size"] is not None


def test_checksum_mismatch_detected(tmp_path, monkeypatch):
    """A modified weight file must be caught by verify_weights()."""
    # Point the weights dir at a copy where one file is corrupted.
    import shutil

    real_dir = checkpoints.WEIGHTS_DIR
    fake_dir = tmp_path / "weights"
    shutil.copytree(real_dir, fake_dir)
    (fake_dir / "spectrogram_normalizer.bin").write_bytes(b"corrupted")

    monkeypatch.setattr(checkpoints, "WEIGHTS_DIR", fake_dir)
    with pytest.raises(checkpoints.ChecksumMismatchError, match="sha256 mismatch"):
        checkpoints.verify_weights()


def test_missing_weight_detected(tmp_path, monkeypatch):
    import shutil

    real_dir = checkpoints.WEIGHTS_DIR
    fake_dir = tmp_path / "weights"
    shutil.copytree(real_dir, fake_dir)
    (fake_dir / "placement_cnn_ckpt_56000.bin").unlink()

    monkeypatch.setattr(checkpoints, "WEIGHTS_DIR", fake_dir)
    with pytest.raises(FileNotFoundError, match="missing"):
        checkpoints.verify_weights()
