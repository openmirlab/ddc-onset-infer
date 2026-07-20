"""Threshold-parameter behavior -- the music-calibration this adoption owns.

Upstream shipped no music-onset threshold (only DDR game cutoffs). This package exposes the
peak-picking threshold as a first-class parameter with a documented music default. These tests
prove it is a real, monotonic knob: a lower threshold yields at least as many onsets as a
higher one, and the default is the documented value.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from ddc_onset_infer import (
    MUSIC_ONSET_THRESHOLD,
    DDCOnsetSession,
    compute_onset_salience,
    detect_onsets,
    find_peaks,
    threshold_peaks,
)

FIXTURE = Path(__file__).parent / "drums_8s.wav"


@pytest.fixture(scope="module")
def drums():
    if not FIXTURE.exists():
        pytest.skip(f"fixture missing: {FIXTURE}")
    audio, sr = sf.read(str(FIXTURE), dtype="float32")
    return np.ascontiguousarray(audio), sr


def test_default_is_documented_value():
    assert MUSIC_ONSET_THRESHOLD == 0.20


def test_default_detect_uses_music_threshold(drums):
    audio, sr = drums
    default = detect_onsets(audio, sr, device="cpu")
    explicit = detect_onsets(audio, sr, device="cpu", threshold=MUSIC_ONSET_THRESHOLD)
    assert default == explicit


def test_lower_threshold_yields_at_least_as_many_onsets(drums):
    audio, sr = drums
    counts = [len(detect_onsets(audio, sr, device="cpu", threshold=t)) for t in (0.05, 0.12, 0.20, 0.30, 0.50)]
    # Monotonically non-increasing as the threshold rises.
    assert counts == sorted(counts, reverse=True), counts
    # And the knob actually moves -- extremes must differ on this real clip.
    assert counts[0] > counts[-1]


def test_threshold_matches_manual_peak_pipeline(drums):
    """detect_onsets is exactly find_peaks + threshold_peaks + frame->seconds, no hidden step."""
    audio, sr = drums
    salience = compute_onset_salience(audio, sr, device="cpu")
    peaks = find_peaks(salience)
    kept = threshold_peaks(salience, peaks, 0.2)
    expected = [f / 100.0 for f in kept]
    assert detect_onsets(audio, sr, device="cpu", threshold=0.2) == expected


def test_session_threshold_override(drums):
    audio, sr = drums
    with DDCOnsetSession(device="cpu") as session:
        few = session.detect_onsets(audio, sr, threshold=0.5)
        many = session.detect_onsets(audio, sr, threshold=0.1)
    assert len(many) >= len(few)


def test_ddr_thresholds_are_not_the_music_default():
    """Guard against a regression that reintroduces the DDR game cutoff as the default."""
    from ddc_onset_infer import DIFFICULTY_TO_THRESHOLD, Difficulty

    assert DIFFICULTY_TO_THRESHOLD[Difficulty.CHALLENGE] != MUSIC_ONSET_THRESHOLD
    assert DIFFICULTY_TO_THRESHOLD[Difficulty.CHALLENGE] > MUSIC_ONSET_THRESHOLD
