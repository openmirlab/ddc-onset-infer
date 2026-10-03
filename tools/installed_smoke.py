"""Exercise an installed wheel's bundled weights and real/silent CPU inference.

Run from outside the checkout: python /path/to/tools/installed_smoke.py /path/to/drums_8s.wav.
Reads: installed ddc_onset_infer facade/checkpoints · numpy · soundfile · torch.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import ddc_onset_infer as ddc
from ddc_onset_infer.checkpoints import verify_weights


def main():
    package = Path(ddc.__file__).resolve()
    checkout = Path(__file__).resolve().parents[1]
    assert package.is_relative_to(Path(sys.prefix).resolve()), package
    assert not package.is_relative_to(checkout / "src"), package
    weights = verify_weights()
    assert len(weights) == 3
    audio, sr = sf.read(sys.argv[1], dtype="float32")
    assert sr == 44100 and audio.shape == (352800,)
    assert np.sqrt(np.mean(audio.astype(np.float64) ** 2)) > 0.01
    torch.set_num_threads(1)
    with ddc.DDCOnsetSession(device="cpu") as session:
        salience = session.infer(audio, sr)
        onsets = session.detect_onsets(audio, sr)
        assert np.isfinite(salience).all() and np.max(salience) > 0.2
        assert len(onsets) == 28
        np.testing.assert_array_equal(salience, session.infer(audio, sr))
    assert session.status == "closed" and not session.loaded
    assert ddc.detect_onsets(audio, sr, device="cpu") == onsets
    silence = np.zeros_like(audio)
    assert np.isfinite(ddc.compute_onset_salience(silence, sr, device="cpu")).all()
    assert ddc.detect_onsets(silence, sr, device="cpu") == []
    print(f"Installed wheel: {package}; torch={torch.__version__}; "
          f"{len(weights)} verified weights; 28 real onsets; zero silence onsets")


if __name__ == "__main__":
    main()
