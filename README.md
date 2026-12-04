# ddc-onset-infer

**Music onset detection with the Dance Dance Convolution onset CNN**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

A lightweight, CPU- and GPU-compatible deep-learning onset detector: give it audio, get
back onset times (seconds) or a raw 100Hz onset-salience curve. Both the code and the
trained weights are MIT-licensed.

---

## Why this exists

`ddc-onset-infer` reprovides the onset-detection model from
[chrisdonahue/ddc_onset](https://github.com/chrisdonahue/ddc_onset) -- Chris Donahue's
clean PyTorch port of the "step placement" CNN from
[Dance Dance Convolution](https://arxiv.org/abs/1703.06891) (ICML 2017). Although that
model was trained to place steps in the rhythm game Dance Dance Revolution, its learned
behavior is that of a general music onset detector, with solid recall on both percussive
and melodic onsets.

The upstream repository is a stalled research release: its entire git history is a single
day (2023-09-22), it carries no tags, no releases, and is not published to PyPI, and it
declares floor-only dependencies (`numpy`, `torch>=1.9.0`) with no ceilings and no
maintainer to keep them working. openmirlab is now the de facto maintainer (see the org
Mission).

This package reprovides that model as a pip/uv-installable, inference-only package with:

- **a documented, tuned working dependency range** (upstream's uncapped `torch>=1.9.0` is
  replaced with a verified range -- see [Dependencies](#dependencies));
- **a music-calibrated onset threshold** exposed as a first-class parameter -- upstream
  shipped only the Dance-Dance-Revolution game cutoffs (see
  [The onset threshold](#the-onset-threshold));
- **an explicit device contract** (`"auto"` / `"cpu"` / `"cuda:N"`, honored-or-raises);
- **a load-once session** for resident processes, plus org-standard naming, packaging,
  weight-integrity metadata, and a test suite.

The model architecture and pre-trained weights are otherwise unchanged from the original
release.

### Where it stands versus alternatives (honest framing)

A hands-on probe (2026-07-20, against the modal / John Glover onset database: 71 files,
501 annotated onsets, F-measure at +/-50ms) found this model is a genuinely competent
dedicated onset detector (percussion F approximately 0.87) but does **not** beat
[madmom](https://github.com/CPJKU/madmom) (percussion 0.87 vs 0.89; pitched 0.80 vs 0.87).
Its distinct value is licensing and footprint: it is the only dedicated deep-learning onset
detector with a fully permissive license on **both** code and weights (madmom's onset
weights are CC-BY-NC-SA-4.0), and its dependency footprint is small (numpy + torch + scipy).
If you need a commercially-clean, dedicated, percussion-competent DL onset detector, this is
the one; if you only need the best F-measure and licensing is not a constraint, measure
against madmom first.

---

## Acknowledgments

The onset model and its PyTorch port are the work of **Chris Donahue**:

- **[Chris Donahue](https://github.com/chrisdonahue)** -- author of the PyTorch port and
  co-author of the original Dance Dance Convolution paper; ported and released this model as
  part of building [Beat Sage](https://beatsage.com).
- **Source repository**: [chrisdonahue/ddc_onset](https://github.com/chrisdonahue/ddc_onset)
  -- the original code and bundled weights this package reprovides.
- **Original research**: *Dance Dance Convolution*, by Chris Donahue, Zachary C. Lipton, and
  Julian McAuley -- [ICML 2017](https://proceedings.mlr.press/v70/donahue17a.html),
  [arXiv:1703.06891](https://arxiv.org/abs/1703.06891).

## Citation

If you use this package, please cite the original DDC paper (bibtex from the
[upstream repository](https://github.com/chrisdonahue/ddc_onset)):

```bibtex
@inproceedings{donahue2017ddc,
  title={{Dance Dance Convolution}},
  author={Donahue, Chris and Lipton, Zachary C and McAuley, Julian},
  booktitle={ICML},
  year={2017},
}
```

---

## Features

- Onset times (seconds) or a raw 100Hz onset-salience curve, from a mono numpy waveform
- A single small CNN (numpy + torch + scipy core; weights bundled, ~2.5MB) -- runs
  comfortably on CPU (roughly 5-20x realtime in the probe)
- Music-calibrated peak-picking threshold, exposed and documented as a tunable parameter
- Load-once `DDCOnsetSession` for resident processes; one-shot functions for scripts
- Explicit `"auto"`/`"cpu"`/`"cuda:N"` device selection, honored-or-raises

---

## Scope

**In scope**: inference (forward pass) only -- computing onset salience and onset times from
audio.

**Out of scope, forever**: model training, the original Dance Dance Revolution step-placement
game pipeline, and any evaluation/benchmark harness. The upstream repo contains no training
loop to strip (it was published as an inference-only port); this package keeps it that way.

### Model weights: bundled by design (documented size-based exception)

`ddc-onset-infer` does **not** download weights at runtime. All three weight files ship
inside the installed package (`src/ddc_onset_infer/weights/*.bin`, ~2.5MB total: the ~1.3MB
trained placement CNN, a ~1.2MB precomputed STFT-window/mel-filterbank state dict, and a tiny
~2.3KB normalizer), so inference runs fully offline immediately after install with no
first-run download.

This is a deliberate, documented exception to the org's default weights contract
(constitution article 4: weights are normally downloaded at runtime). The exception is
size-based -- the same justification as lv-chordia's bundled 28MB ensemble and
drum-classifier-infer's ~7.3MB, and at ~2.5MB well under either. `config/checkpoints.toml`
records each file's sha256, size, role, and provenance;
`ddc_onset_infer.checkpoints.verify_weights()` checks the bundled bytes against those digests,
and `DDCOnsetSession(...).cache_info()` reports them.

The code and all bundled weights ship under the same single **MIT** license -- there is no
code/weights license split (verified against the upstream `LICENSE` file and GitHub's license
API, both MIT). This clean MIT-on-both pairing is the reason this model was worth adopting.

---

## Install

`ddc-onset-infer` is not published on PyPI. With access to this repository,
install from a clone:

```bash
git clone https://github.com/openmirlab/ddc-onset-infer.git
cd ddc-onset-infer
python -m pip install .
# Optional: soundfile for CLI input and resampy for non-44.1 kHz audio
python -m pip install ".[cli,resample]"
```

## Quick Start

```python
import soundfile as sf
from ddc_onset_infer import detect_onsets

audio, sr = sf.read("drums.wav", dtype="float32")   # mono float32; 44.1kHz is native
onsets = detect_onsets(audio, sr, device="auto")    # list of onset times in seconds
print(onsets[:5])
# [0.12, 0.37, 0.61, 0.86, 1.10]
```

```bash
ddc-onset-infer drums.wav --device auto --threshold 0.20
```

> **Note on caching**: `detect_onsets(...)` and `compute_onset_salience(...)` build a
> throwaway model per call. If you process many files in one process, hold a
> `DDCOnsetSession` (below) instead -- it loads the model once and reuses it.

---

## Usage

### Load-once session (resident processes)

```python
import soundfile as sf
from ddc_onset_infer import DDCOnsetSession

with DDCOnsetSession(device="auto") as session:      # loads the model once
    for path in ("a.wav", "b.wav", "c.wav"):
        audio, sr = sf.read(path, dtype="float32")
        onsets = session.detect_onsets(audio, sr, threshold=0.20)   # no reload
        salience = session.infer(audio, sr)                          # raw 100Hz curve
```

`DDCOnsetSession(device=...).load()` constructs the model once; `infer()` / `detect_onsets()`
reuse it across any number of calls. Construction is lazy: call `load()` before inference,
or use the context manager. `release()` drops in-memory models and allows a later `load()`;
`close()` is idempotent and permanently closes the session. Create a new session after closing.
The context manager loads on enter and closes on exit, including when its body raises.

`status` reports `"unloaded"`, `"loaded"`, `"released"`, `"failed"`, or `"closed"`.
A failed or interrupted load clears model references, reports `"failed"`, and re-raises the
original error; a later `load()` can retry. Inference requires `"loaded"` and never loads
implicitly. `cache_info()` reports bundled-weight integrity; releasing or closing leaves
those files intact. Sessions are intended for sequential use, not concurrent lifecycle calls.

### The onset threshold

Onset times come from picking peaks in the salience curve and keeping those at or above a
threshold. This is the one knob that matters most, and it deserves an honest explanation:

- Upstream shipped **no** music-onset threshold -- only the Dance-Dance-Revolution game
  cutoffs (~0.289 at the CHALLENGE difficulty), which upstream itself calls "likely
  irrelevant for other applications."
- This package's default, `MUSIC_ONSET_THRESHOLD = 0.20`, comes from a single hands-on probe
  against **one** small onset database (the modal set), where ~0.20 beat the DDR default by
  roughly 0.06-0.12 F-measure. It is a reasonable, better-than-DDR **starting point, not a
  rigorously optimized value**, and it was tuned on one corpus.
- Different material wants different cutoffs. In that probe, percussion and pitched onsets
  behaved differently. **Treat the threshold as a knob to sweep per material** -- lower it
  for recall, raise it for precision:

```python
onsets = detect_onsets(audio, sr, threshold=0.12)   # more onsets (higher recall)
onsets = detect_onsets(audio, sr, threshold=0.30)   # fewer onsets (higher precision)
```

For full control, work with the salience curve and peak primitives directly:

```python
from ddc_onset_infer import compute_onset_salience, find_peaks, threshold_peaks, FRAME_RATE

salience = compute_onset_salience(audio, sr)     # float32, 100Hz
peaks = find_peaks(salience)                     # ALL local maxima, unfiltered
kept = threshold_peaks(salience, peaks, 0.20)    # frame indices above threshold
times = [f / FRAME_RATE for f in kept]           # seconds
```

### Device selection

`device` accepts `"auto"` (CUDA if available, else CPU), `"cpu"`, `"cuda"`, or `"cuda:N"`.
An explicit CUDA request on a machine without that device raises `RuntimeError` -- it never
silently falls back to CPU (constitution article 4b). `"auto"` is the only value whose
resolution depends on the machine.

### Sample rate

The model's native rate is 44.1kHz mono. Audio at another rate is resampled automatically
**only if** the optional `resample` extra (resampy) is installed; otherwise a clear error
asks you to install it or resample yourself. Passing already-44.1kHz mono audio needs no
extra.

---

## Dependencies

Upstream declared floor-only, uncapped dependencies (`numpy`, `torch>=1.9.0`) and is no
longer maintained, so this package owns keeping the range working:

- **torch >= 2.0** (org floor). The model uses only long-stable torch surface, so no upper
  cap is imposed; it is verified working through **torch 2.13.x (CPU)** against upstream's own
  regression fixture. See `CLAUDE.md` for how the ceiling is re-verified.
- **numpy >= 2.2.6** (newest numpy 2.x line still supporting Python 3.10).
- **scipy >= 1.13** (core -- `find_peaks` uses `scipy.signal.argrelextrema`).

`resampy` (numba-based) and `soundfile` are kept out of the core install as optional extras
on purpose.

---

## Browser JavaScript and verified ONNX

The standalone [JavaScript entry](js/README.md) accepts canonical finite mono
float32 PCM at44,100Hz and returns the native100Hz salience curve plus onset
frame indices/times. It owns the frontend and music peak picker; CHALLENGE
model difficulty and the0.20 default threshold are preserved. The host supplies
ONNX Runtime; no npm publication is required.

The Git repository is public. Clone a reviewed source commit and copy its JS
modules and notices following the [installation guide](js/README.md). The earlier
sanitized, revision-pinned `source.tar.gz` remains available alongside separately
licensed ONNX/DSP artifacts in `openmirlab/ddc-onset-onnx`; the model card links
that archive with its exact revision/digest. The JS entry embeds the verified model/DSP
URLs and digests at revision `f30b26179313a7507fced84afd1767c138993314`.
[Installation instructions](js/README.md) cover extraction, runtime copying,
ORT/WASM assets, integrity and disposal.
Historical recorded audio fixtures are excluded from the HF source snapshot.

Export tooling is optional: install `.[onnx]` and run
`python tools/export_onnx.py /path/to/dedicated-output [audio files...]`.
The exporter uses a separate model copy, checks the graph and compares all
selected fixtures against a freshly loaded unpatched native pipeline. It promotes
its staged model/DSP directory only after salience error<=1e-4 and identical
native onset frames. Failure preserves a previous destination. Default verification
uses original generated percussion with nonempty onsets and true silence;
`--fixture-cache` adds the selected licensed real-music cases. ONNX tools are
outside normal Python inference dependencies.

The JS entry reuses loaded assets/session, supports disposal/reload and download
retry, and validates inputs before expensive work. AbortSignal checks have explicit
boundaries; synchronous FFT and ONNX execution are not promised interruptible.
Only selected Chromium/ORT-Web1.23.2 WASM execution is measured. File decoding,
downmix/resampling, mobile, WebGPU, streaming and Worker execution remain separate.

## Development

```bash
git clone https://github.com/openmirlab/ddc-onset-infer.git
cd ddc-onset-infer
uv venv && uv pip install -e ".[dev,cli]"
pytest tests/ -v
```

The suite covers the inference-only gate, device resolution, the load-once session
(including a no-reload-across-calls proof), threshold behavior, weight-checksum verification,
and a pinned onset-detection regression against a real percussion clip. No network access or
GPU is required; the weights and test fixtures are tracked in the repo.

CPU lifecycle parity is also guarded by `pytest tests/test_lifecycle_baseline.py -v`: it
compares all five difficulties on the real drum fixture and equal-length silence, skipping
exact floating-point checks when the recorded numerical environment differs.

GitHub CI runs tests, lint, wheel-from-sdist builds, and installed-wheel inference on
Python 3.10–3.13 with CPU Torch. Source archives include the tests, fixtures, and verification
tools; wheels contain the runtime and bundled model data. Failed CI runs retain dependency
versions, Torch environment details, and pytest results for numerical-regression diagnosis.

---

## License

**MIT License** -- Copyright (c) 2023 Chris Donahue (original code and weights); openmirlab
maintains this repackaging under the same license. See [LICENSE](LICENSE) for full details.

---

## Support

- **Issues**: report bugs against this package at
  [openmirlab/ddc-onset-infer](https://github.com/openmirlab/ddc-onset-infer/issues)
- **Upstream**: for questions about the onset model or the DDC research, see
  [chrisdonahue/ddc_onset](https://github.com/chrisdonahue/ddc_onset)
