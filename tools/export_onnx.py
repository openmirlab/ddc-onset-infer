"""Verified DDC ONNX export and exact frontend constants, outside runtime imports.

The graph folds fixed CHALLENGE difficulty into the original CNN and vectorizes
its seven-frame context. A fresh unpatched public session supplies every reference.
Reads: ddc_onset_infer session/checkpoints, tool-only ONNX Runtime, supplied audio.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ddc_onset_infer import DDCOnsetSession
from ddc_onset_infer.checkpoints import checkpoint_fingerprint, verify_weights
from ddc_onset_infer.onset import find_peaks, threshold_peaks

OUTPUT_FILES = {"ddc.onnx", "frontend.json", "verification.json"}


class Export(torch.nn.Module):
    """Separate export copy; no native session/model method is patched."""

    def __init__(self):
        super().__init__()
        fresh = DDCOnsetSession(device="cpu").load()
        self.normalizer = fresh._normalize
        self.net = fresh._place
        weight = self.net.dense0.weight.detach()
        self.register_buffer("dense0_kernel", weight[:, :1120].reshape(256, 7, 160).permute(0, 2, 1).contiguous())
        self.register_buffer("dense0_bias", self.net.dense0.bias.detach() + weight[:, 1124])

    def forward(self, features):
        x = self.normalizer(features).permute(2, 0, 1).unsqueeze(0)
        x = self.net.conv(F.pad(x, (0, 0, 7, 7)))
        x = x.permute(0, 3, 1, 2).reshape(1, 160, -1)
        x = F.relu(F.conv1d(x, self.dense0_kernel, self.dense0_bias))
        x = F.relu(F.conv1d(x, self.net.dense1.weight.unsqueeze(2), self.net.dense1.bias))
        x = F.conv1d(x, self.net.output.weight.unsqueeze(2), self.net.output.bias)
        return torch.sigmoid(x).reshape(-1)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def synthetic_music(seconds=6):
    """Original deterministic percussion fixture; no third-party recording."""
    sr = 44100
    audio = np.zeros(round(seconds * sr), dtype=np.float64)
    rng = np.random.default_rng(7)
    for start in range(0, len(audio), sr // 2):
        n = min(sr // 4, len(audio) - start)
        t = np.arange(n) / sr
        audio[start:start + n] += .4 * np.exp(-t * 25) * (np.sin(2 * np.pi * 110 * t) + .3 * rng.standard_normal(n))
    return audio.astype(np.float32)


def fixtures(paths=(), cache=None):
    """Canonical PCM plus public provenance; arbitrary local paths are not retained."""
    import soundfile as sf
    from scipy.signal import resample_poly

    def load(path):
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if sr != 44100:
            divisor = math.gcd(sr, 44100)
            audio = resample_poly(audio, 44100 // divisor, sr // divisor)
        return np.ascontiguousarray(audio, dtype=np.float32)

    rows = [("synthetic-percussion-6s", synthetic_music(), {"kind": "generated", "seed": 7})]
    rows += [(f"supplied-{i}", load(path), {"kind": "supplied-audio", "file_sha256": sha(path)}) for i, path in enumerate(paths)]
    if cache:
        sources = [("orchestra", "Hungarian_Dance_number_5_-_Allegro_in_F_sharp_minor_(string_orchestra).hq.ogg"), ("song", "Karissa_Hobbs_-_Lets_Go_Fishin.ogg")]
        for label, filename in sources:
            path = Path(cache) / filename
            audio = load(path)
            provenance = {"url": "https://librosa.org/data/audio/" + filename, "sha256": sha(path), "license": "Public Domain Mark 1.0" if label == "orchestra" else "CC BY 3.0"}
            rows += [(f"{label}-{seconds}s", audio[:seconds * 44100], provenance) for seconds in (6, 12, 36)]
            if label == "song":
                rows += [("song-6.013s", audio[:round(6.013 * 44100)], provenance), ("song-6s-plus-2s-silence", np.concatenate((audio[:6 * 44100], np.zeros(2 * 44100, np.float32))), provenance)]
    rows += [("silence-6s", np.zeros(6 * 44100, np.float32), {"kind": "generated-silence"})]
    return rows


def _write_graph(path):
    with torch.no_grad():
        torch.onnx.export(Export().eval(), (torch.randn(603, 80, 3),), str(path), input_names=["features"], output_names=["salience"], dynamic_axes={"features": {0: "frames"}, "salience": {0: "frames"}}, opset_version=17, dynamo=False)


def export(output, audio=(), fixture_cache=None):
    """Stage an artifact directory and promote it only after every comparison passes."""
    import onnx
    import onnxruntime as ort

    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(p.name not in OUTPUT_FILES for p in output.iterdir())):
        raise ValueError("output must be an absent directory or contain only exporter artifacts")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".ddc-export-", dir=output.parent))
    backup = None
    try:
        torch.set_num_threads(4)
        verify_weights()
        _write_graph(stage / "ddc.onnx")
        onnx.checker.check_model(str(stage / "ddc.onnx"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        session = ort.InferenceSession(str(stage / "ddc.onnx"), options, providers=["CPUExecutionProvider"])
        reference = DDCOnsetSession(device="cpu").load()
        assets = {}
        for n in (1024, 2048, 4096):
            mel = getattr(reference._extract, f"mel_{n}").detach().numpy()
            assets[str(n)] = {"window": getattr(reference._extract, f"window_{n}").detach().numpy().tolist(), "mel": [[[int(k), float(mel[k, b])] for k in np.flatnonzero(mel[:, b])] for b in range(80)]}
        (stage / "frontend.json").write_text(json.dumps(assets, separators=(",", ":")))
        receipt = {"upstream_commit": "d02aad36297a90e00848c32f6492fad1b43b7912", "checkpoints": checkpoint_fingerprint(), "contract": {"input": "features float32 [frames,80,3], dynamic frames", "output": "salience float32 [frames]", "pcm": "mono float32 44100Hz, frontend supplied by JS", "difficulty": "CHALLENGE", "threshold": .2, "opset": 17}, "environment": {"torch": torch.__version__, "numpy": np.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__}, "gate": {"salience_maxabs": 1e-4, "identical_onset_frames": True}, "fixtures": [], "rewrites": ["Vectorize chunked CNN; dense0 seven-frame context becomes Conv1d; fixed CHALLENGE one-hot folded into bias; no quantization."]}
        for name, pcm, provenance in fixtures(audio, fixture_cache):
            if pcm.ndim != 1 or not pcm.size or not np.isfinite(pcm).all():
                raise ValueError("verification audio must be nonempty finite mono PCM")
            with torch.no_grad():
                expected = reference.infer(pcm, 44100)
                features = reference._extract(torch.from_numpy(pcm).reshape(1, -1))[0].numpy()
            got = session.run(None, {"features": features})[0]
            if got.shape != expected.shape or not np.isfinite(got).all():
                raise ValueError("invalid ONNX salience output")
            error = float(np.abs(got - expected).max())
            peaks = [int(i) for i in threshold_peaks(expected, find_peaks(expected), .2)]
            actual_peaks = [int(i) for i in threshold_peaks(got, find_peaks(got), .2)]
            peak = float(np.abs(expected).max())
            row = {"name": name, "samples": len(pcm), "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest(), "provenance": provenance, "frames": len(expected), "reference_peak": peak, "salience_maxabs": error, "error_relative_to_peak": error / peak if peak else None, "onset_frames": peaks, "identical_onset_frames": peaks == actual_peaks, "passed": error <= 1e-4 and peaks == actual_peaks}
            receipt["fixtures"].append(row)
            if not row["passed"]:
                raise ValueError(f"unpatched reference comparison failed for {name}: {error}")
        root = Path(__file__).resolve().parents[1]
        receipt["source_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() if (root / ".git").exists() else None
        receipt["source_dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip()) if receipt["source_commit"] else None
        receipt["files"] = {name: {"bytes": (stage / name).stat().st_size, "sha256": sha(stage / name)} for name in ("ddc.onnx", "frontend.json")}
        (stage / "verification.json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
        reference.close()
        if output.exists():
            backup = Path(tempfile.mkdtemp(prefix=".ddc-previous-", dir=output.parent))
            backup.rmdir()
            os.replace(output, backup)
        try:
            os.replace(stage, output)
        except BaseException:
            if backup is not None:
                os.replace(backup, output)
                backup = None
            raise
        if backup is not None:
            shutil.rmtree(backup)
        return receipt
    finally:
        if stage.exists():
            shutil.rmtree(stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="dedicated output directory, replaced only on success")
    parser.add_argument("audio", type=Path, nargs="*")
    parser.add_argument("--fixture-cache", type=Path, help="optional licensed librosa source cache, expands to nine original cases")
    args = parser.parse_args()
    result = export(args.output, args.audio, args.fixture_cache)
    print(json.dumps({"output": str(args.output), "files": result["files"], "fixtures": len(result["fixtures"])}, indent=2))
