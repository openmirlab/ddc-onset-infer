"""Command-line entry point for ddc-onset-infer.

`ddc-onset-infer path/to/audio.wav [--device auto] [--threshold 0.20]` prints detected onset
times (seconds), one per line. Audio loading uses soundfile (optional, only pulled in for the
CLI) so the core library stays numpy+torch+scipy; the importable API takes raw numpy arrays
and never depends on an audio-file reader.

Reads: argparse · numpy · .onset · .constants
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .__about__ import __version__
from .constants import MUSIC_ONSET_THRESHOLD
from .onset import detect_onsets


def _load_audio_mono(path: str) -> tuple[np.ndarray, int]:
    try:
        import soundfile as sf
    except ImportError:
        sys.exit(
            "The CLI needs soundfile to read audio files. Install it with "
            "`pip install ddc-onset-infer[cli]` (or `pip install soundfile`). The Python API "
            "(ddc_onset_infer.detect_onsets) takes a numpy array and needs no audio reader."
        )
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)  # downmix to mono
    return np.ascontiguousarray(audio), sr


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ddc-onset-infer",
        description="Detect musical onset times from audio using the Dance Dance "
        "Convolution onset CNN.",
    )
    parser.add_argument("audio", help="path to an audio file")
    parser.add_argument(
        "--device",
        default="auto",
        help="'auto' (default), 'cpu', 'cuda', or 'cuda:N'. An explicit unavailable device "
        "raises rather than silently falling back.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=MUSIC_ONSET_THRESHOLD,
        help=f"onset salience cutoff (default {MUSIC_ONSET_THRESHOLD}, music-calibrated). "
        "Lower for recall, higher for precision; tune per material.",
    )
    parser.add_argument("--version", action="version", version=f"ddc-onset-infer {__version__}")
    args = parser.parse_args(argv)

    audio, sr = _load_audio_mono(args.audio)
    onsets = detect_onsets(audio, sr, device=args.device, threshold=args.threshold)
    for t in onsets:
        print(f"{t:.3f}")


if __name__ == "__main__":
    main()
