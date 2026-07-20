"""Fixed model constants and the two onset-salience thresholds this package exposes.

The audio/frame-rate constants and the ``Difficulty`` enum are moved verbatim from upstream
(``chrisdonahue/ddc_onset``). The one addition this adoption owns is
``MUSIC_ONSET_THRESHOLD`` -- a music-calibrated peak-picking default, kept here as the single
owner of that value so the facade, the session, and the docs never disagree on it. Read its
docstring before trusting it: it is a reasonable starting point, not an optimized constant.

Reads: enum
"""

from enum import Enum

SAMPLE_RATE = 44100
FRAME_RATE = 100


# Coarse difficulties from DDR. For general onset detection use, CHALLENGE is a good default.
class Difficulty(Enum):
    BEGINNER = 0
    EASY = 1
    MEDIUM = 2
    HARD = 3
    CHALLENGE = 4


# Thresholds tuned on Dance Dance Revolution validation data. Here for testing / posterity
# and, in upstream's own words, "likely irrelevant for other applications" -- they are the
# game's per-difficulty step-placement cutoffs, NOT a music-onset default. Do not reach for
# these when detecting musical onsets; use MUSIC_ONSET_THRESHOLD below. Kept only so the
# upstream regression fixture (tests/test_regression.py) can still be reproduced exactly.
DIFFICULTY_TO_THRESHOLD = {
    Difficulty.BEGINNER: 0.15325437,
    Difficulty.EASY: 0.23268291,
    Difficulty.MEDIUM: 0.29456162,
    Difficulty.HARD: 0.29084727,
    Difficulty.CHALLENGE: 0.28875697,
}

# Music-calibrated peak-picking threshold -- the default salience cutoff for
# `detect_onsets(...)` / `DDCOnsetSession.detect_onsets(...)`.
#
# HONEST PROVENANCE, read before trusting this number: upstream ships NO music-onset
# threshold at all -- only the Dance-Dance-Revolution game cutoffs above (~0.289 at
# CHALLENGE). This 0.20 default comes from a single hands-on probe (2026-07-20) against one
# small onset database (the modal / John Glover set: 71 files, 501 annotated onsets, F-measure
# at +/-50ms), where ~0.20 beat the DDR CHALLENGE default by roughly 0.06-0.12 F. It is a
# reasonable, better-than-DDR STARTING POINT, NOT a rigorously optimized value, and it was
# tuned on ONE corpus. Different material wants different cutoffs: in that probe percussion
# and pitched onsets behaved differently, and a caller should treat this as a knob to sweep
# per-material, not a universal constant. It is a first-class parameter everywhere precisely
# so you can override it -- lower for recall, higher for precision.
MUSIC_ONSET_THRESHOLD = 0.20
