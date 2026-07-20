"""ddc_onset_infer -- inference-only music onset detection from Dance Dance Convolution.

Public API:
    - detect_onsets(audio, sr, ...) -> list[float]      one-shot onset times (seconds)
    - compute_onset_salience(audio, sr, ...) -> ndarray one-shot raw 100Hz salience curve
    - DDCOnsetSession                                   load-once session for repeated calls
    - find_peaks / threshold_peaks                      the peak-picking primitives
    - MUSIC_ONSET_THRESHOLD, Difficulty, FRAME_RATE, SAMPLE_RATE
    - resolve_device                                    device-string contract
    - checkpoints (module)                              weight integrity/provenance
"""

from .__about__ import __version__
from .constants import (
    DIFFICULTY_TO_THRESHOLD,
    FRAME_RATE,
    MUSIC_ONSET_THRESHOLD,
    SAMPLE_RATE,
    Difficulty,
)
from .device import resolve_device
from .onset import (
    DDCOnsetSession,
    compute_onset_salience,
    detect_onsets,
    find_peaks,
    threshold_peaks,
)

__all__ = [
    "__version__",
    "detect_onsets",
    "compute_onset_salience",
    "DDCOnsetSession",
    "find_peaks",
    "threshold_peaks",
    "resolve_device",
    "MUSIC_ONSET_THRESHOLD",
    "DIFFICULTY_TO_THRESHOLD",
    "Difficulty",
    "FRAME_RATE",
    "SAMPLE_RATE",
]
