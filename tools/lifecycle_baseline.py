"""Capture/check exact CPU lifecycle parity with source, input and weight provenance.

Record with --record --source-commit ORIGINAL_COMMIT in a clean checkout before runtime
edits; subsequent runs omit both flags. Float comparisons require the recorded environment.
Reads: public DDC facade · checkpoints · soundfile · numpy · torch · scipy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import scipy
import soundfile as sf
import torch

from ddc_onset_infer import Difficulty, compute_onset_salience, detect_onsets
from ddc_onset_infer.checkpoints import verify_weights
from ddc_onset_infer.constants import DIFFICULTY_TO_THRESHOLD
from ddc_onset_infer.onset import find_peaks, threshold_peaks

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/lifecycle_cpu"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment():
    cpu = next(
        (line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
         if line.startswith("model name")), "unknown"
    ) if Path("/proc/cpuinfo").exists() else platform.processor()
    return dict(python=platform.python_version(), torch=torch.__version__,
                numpy=np.__version__, scipy=scipy.__version__, soundfile=sf.__version__,
                machine=platform.machine(), cpu=cpu, device="cpu", threads=1,
                torch_config=torch.__config__.show())


def capture():
    torch.set_num_threads(1)
    weights = verify_weights()
    audio, sr = sf.read(ROOT / "tests/drums_8s.wav", dtype="float32")
    assert sr == 44100 and audio.shape == (352800,)
    assert float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) > 0.01
    arrays = {}
    inputs = {}
    for name, samples in (("drums", audio), ("silence", np.zeros_like(audio))):
        inputs[name] = dict(shape=list(samples.shape), dtype=str(samples.dtype), sr=sr,
                            sha256=hashlib.sha256(samples.tobytes()).hexdigest(),
                            rms=float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))))
        for difficulty in Difficulty:
            key = f"{name}_{difficulty.name}"
            salience = compute_onset_salience(samples, sr, device="cpu", difficulty=difficulty)
            arrays[key + "_salience"] = salience
            arrays[key + "_onsets"] = np.asarray(detect_onsets(
                samples, sr, device="cpu", difficulty=difficulty), dtype=np.float64)
            arrays[key + "_ddr_onsets"] = np.asarray(threshold_peaks(
                salience, find_peaks(salience), DIFFICULTY_TO_THRESHOLD[difficulty]),
                dtype=np.float64) / 100.0
    metadata = dict(environment=environment(), inputs=inputs,
                    source_commit=subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
                    if (ROOT / ".git").exists() else None,
                    source_sha256={str(p.relative_to(ROOT)): digest(p)
                                   for p in sorted((ROOT / "src").rglob("*.py"))},
                    input_file_sha256=digest(ROOT / "tests/drums_8s.wav"),
                    manifest_sha256=digest(ROOT / "src/ddc_onset_infer/config/checkpoints.toml"),
                    weights={name: dict(sha256=digest(path), size=path.stat().st_size)
                             for name, path in weights.items()},
                    outputs={key: dict(shape=list(value.shape), dtype=str(value.dtype),
                                       finite=int(np.isfinite(value).sum()),
                                       nan=int(np.isnan(value).sum()),
                                       rms=float(np.sqrt(np.mean(value.astype(np.float64) ** 2)))
                                       if value.size and np.isfinite(value).all() else None)
                             for key, value in arrays.items()})
    return arrays, metadata


def check():
    recorded = json.loads(FIXTURE.with_suffix(".json").read_text())
    if environment() != recorded["environment"]:
        return "recorded CPU environment differs; exact float replay skipped"
    actual, metadata = capture()
    for field in ("inputs", "input_file_sha256", "manifest_sha256", "weights"):
        assert metadata[field] == recorded[field], field
    with np.load(FIXTURE.with_suffix(".npz")) as expected:
        assert set(actual) == set(expected.files)
        for key, value in actual.items():
            reference = expected[key]
            assert value.dtype == reference.dtype
            np.testing.assert_array_equal(value, reference, err_msg=key)
    print(f"Exact CPU replay: {len(actual)} arrays match (including NaN positions); "
          "max abs/RMS = 0 for finite salience arrays")
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--source-commit", help="full original source commit required to record")
    args = parser.parse_args()
    if args.record:
        if not args.source_commit or not (ROOT / ".git").exists():
            parser.error("--record requires --source-commit and a clean original Git checkout")
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
        if head != args.source_commit or dirty:
            parser.error("--record requires clean Git source matching --source-commit exactly")
        arrays, metadata = capture()
        np.savez_compressed(FIXTURE.with_suffix(".npz"), **arrays)
        FIXTURE.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(json.dumps(metadata, indent=2))
    else:
        reason = check()
        if reason:
            raise SystemExit(reason)
