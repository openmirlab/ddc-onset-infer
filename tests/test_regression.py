"""Golden regression: upstream feature-parity + pinned onsets on a real percussion clip.

Two guards:
1. `test_upstream_placement_parity` -- runs the bundled normalizer+CNN on upstream's own
   reference features and checks the placement scores match upstream's committed reference
   scores (and the exact per-difficulty peak counts upstream's own test asserts). This proves
   the rename/repackage did not perturb the model numerically.
2. `test_drums_onsets_pinned` -- runs the full public detect_onsets() path on a real 8s drum
   clip (a slice of a demucs-separated stem) and pins the exact onset times, so a future
   torch/numpy/code change cannot silently alter detected onsets.

Onset times are exact multiples of 0.01s (frame index / 100Hz) -- a discrete output that
absorbs float ULP noise, so it may be asserted on any platform (constitution article 2's
"discrete outputs may assert everywhere").
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from ddc_onset_infer import Difficulty, detect_onsets
from ddc_onset_infer.cnn import PlacementCNN, SpectrogramNormalizer
from ddc_onset_infer.constants import DIFFICULTY_TO_THRESHOLD
from ddc_onset_infer.onset import find_peaks, threshold_peaks

TESTS = Path(__file__).parent

# Golden onset times (seconds) for tests/drums_8s.wav at the default music threshold (0.20),
# recorded on torch 2.13.0 (CPU) / numpy 2.5.1. Discrete (k/100s), safe to assert anywhere.
GOLDEN_DRUMS_ONSETS_0_20 = [
    0.15, 0.42, 0.66, 0.84, 1.02, 1.50, 1.86, 2.13, 2.35, 2.55,
    2.68, 3.20, 3.40, 3.56, 4.40, 4.88, 5.25, 5.53, 5.73, 5.94,
    6.09, 6.53, 6.79, 6.92, 7.16, 7.39, 7.60, 7.78,
]

# Upstream's own committed per-difficulty (num_peaks, num_thresholded) for the short ref.
UPSTREAM_SHORT_PEAKS = {0: (69, 0), 1: (69, 0), 2: (68, 1), 3: (68, 3), 4: (66, 7)}


def test_upstream_placement_parity():
    feats_fp = TESTS / "short_essentia_feats_ref.npy"
    scores_fp = TESTS / "short_essentia_feats_ref_ddc_placement_scores.pkl"
    if not feats_fp.exists() or not scores_fp.exists():
        pytest.skip("upstream reference fixtures not present")

    feats = torch.tensor(np.load(feats_fp))
    normalizer = SpectrogramNormalizer().eval()
    placement = PlacementCNN().eval()
    with torch.no_grad():
        diffs = torch.tensor([d.value for d in Difficulty], dtype=torch.int64)
        scores = placement(normalizer(feats), diffs).numpy()

    with open(scores_fp, "rb") as handle:
        ref = pickle.load(handle, encoding="latin1")
    ref = np.array([ref[d.value] for d in Difficulty])

    # Upstream's own bound was total absolute error < 2e-3 across all difficulties.
    assert float(np.sum(np.abs(scores - ref))) < 2e-3

    for d in Difficulty:
        peaks = find_peaks(scores[d.value])
        kept = threshold_peaks(scores[d.value], peaks, DIFFICULTY_TO_THRESHOLD[d])
        assert (len(peaks), len(kept)) == UPSTREAM_SHORT_PEAKS[d.value]


def test_drums_onsets_pinned():
    fixture = TESTS / "drums_8s.wav"
    if not fixture.exists():
        pytest.skip(f"fixture missing: {fixture}")
    audio, sr = sf.read(str(fixture), dtype="float32")
    assert sr == 44100

    onsets = detect_onsets(np.ascontiguousarray(audio), sr, device="cpu", threshold=0.20)
    rounded = [round(t, 2) for t in onsets]
    assert rounded == GOLDEN_DRUMS_ONSETS_0_20, (
        f"onset regression: got {len(rounded)} onsets, expected "
        f"{len(GOLDEN_DRUMS_ONSETS_0_20)}\n got={rounded}"
    )
