# CLAUDE.md

**Distribution:** `ddc-onset-infer` is not on PyPI; repository access is required for the source installation in README.md.

Guidance for Claude Code (or any agent) working in this repository.

## What this package is

`ddc-onset-infer` is an **inference-only** music onset detector: given a mono float32
waveform it returns onset times (seconds) via `detect_onsets(...)`, or the raw 100Hz
onset-salience curve via `compute_onset_salience(...)`. It packages the "step placement" CNN
from *Dance Dance Convolution* (Donahue, Lipton, McAuley -- ICML 2017, arXiv:1703.06891), as
released in Chris Donahue's PyTorch port [chrisdonahue/ddc_onset](https://github.com/chrisdonahue/ddc_onset).

Adopted 2026-07-20: the upstream repo's entire git history is a single day (2023-09-22, 18
commits), it has no tags, no releases, is not on PyPI, and declares uncapped floor-only deps
(`numpy`, `torch>=1.9.0`) -- a stalled research release. openmirlab is now the de facto
maintainer (constitution Mission).

If you find yourself adding a training loop, a dataset loader, or an eval/benchmark harness
here, stop -- that does not belong in this package.

## Why this was adopted (and its honest standing)

A hands-on probe (2026-07-20, modal / John Glover onset DB: 71 files, 501 onsets, F at
+/-50ms) found this is a genuinely competent dedicated onset detector (percussion F approx
0.87) but does NOT beat madmom (percussion 0.87 vs 0.89; pitched 0.80 vs 0.87). It was
adopted anyway for ONE reason: it is the only dedicated deep-learning onset detector with a
fully permissive license on **both code AND weights** (MIT/MIT). madmom's onset weights are
CC-BY-NC-SA-4.0; Spotify basic-pitch is an AMT byproduct weak on percussion. So the value
here is "commercially-clean, dedicated, percussion-competent DL onset detector," not
best-in-class F-measure.

## The two maintenance surfaces this adoption OWNS (read before touching deps or the threshold)

### 1. Version guardianship (constitution article 3)

Upstream is dead and shipped `torch>=1.9.0` with no ceiling. We now own keeping this working
across torch/numpy upgrades. The floors and tested ceiling in `pyproject.toml` are set from
actually installing and running the model, not guessed:

- `torch>=2.0` (org floor), **verified working through torch 2.13.0 (CPU)** against upstream's
  own regression fixture (`tests/test_regression.py::test_upstream_placement_parity`, total
  abs error < 2e-3, exact per-difficulty peak counts). No upper cap is imposed because the
  model uses only long-stable torch surface (`nn.Conv2d/Linear/MaxPool2d`, `F.pad/relu/one_hot`,
  `torch.fft.rfft`, `torch.sigmoid`) with no deprecated calls -- but "no cap" is a bet, not a
  guarantee. **To raise the tested ceiling: bump torch, run `pytest tests/ -v`, confirm
  `test_upstream_placement_parity` and `test_drums_onsets_pinned` still pass, then update the
  version note in `pyproject.toml` AND README's Dependencies section in the same change.**
- `numpy>=2.2.6` -- newest 2.x line still supporting Python 3.10 (numpy>=2.3 needs 3.11,
  >=2.5 needs 3.12; constitution article 3's numpy/Python-floor trap). The code uses only
  stable numpy surface with no removed aliases.
- `scipy>=1.13` is CORE, not optional: `find_peaks()` uses `scipy.signal.argrelextrema`. This
  is the one non-obvious core dep (upstream imported scipy lazily and called it optional).

This class of breakage bit multiple sibling packages the same week (numba/llvmlite Python-3.13
traps, torchaudio soundfile-backend removal). The footprint here is small, so maintenance is
LOW -- but "low" is not "zero": a future torch that changes `torch.fft.rfft` output or
`load_state_dict` strictness would need a fixture re-verify. That is the realistic burden.

### 2. Music threshold ownership (a real one-time-plus-upkeep piece of work)

Upstream's peak-picking ships NO music-calibrated threshold -- `find_peaks()` returns ALL
local maxima, and the only cutoffs upstream provides are the Dance-Dance-Revolution *game*
values (`DIFFICULTY_TO_THRESHOLD`, ~0.289 at CHALLENGE), which upstream itself calls "likely
irrelevant for other applications."

This package exposes the threshold as a first-class parameter (`threshold=` on
`detect_onsets` and `DDCOnsetSession.detect_onsets`) with a documented music default,
`MUSIC_ONSET_THRESHOLD = 0.20`, owned in `constants.py`. **That 0.20 is honest about its
provenance and you must keep it so**: it comes from one probe against one small onset DB
(the modal set), where ~0.20 beat the DDR default by roughly 0.06-0.12 F. It is a reasonable
STARTING POINT, not an optimized universal constant, and percussion vs pitched material want
different cutoffs. Do NOT quietly promote it to "the right value," and do NOT reintroduce the
DDR game cutoff as the default (guarded by `test_ddr_thresholds_are_not_the_music_default`).
If someone runs a larger calibration and wants to move it, that is a documented, CHANGELOG'd
decision, not a silent edit -- update `constants.py`'s docstring, the README threshold
section, and the golden fixture in `test_regression.py` together.

## Package rename: `ddc_onset` -> `ddc_onset_infer`

Fresh openmirlab adoption, so per constitution article 1 the importable package is
`ddc_onset_infer` (PyPI `ddc-onset-infer`), src-layout. All internal imports updated. The
bundled weight files keep their original artifact names.

## Inference-only gate: nothing to strip, guarded anyway

Upstream was published as an inference-only port -- its "Original training" README section
points at a *separate* TensorFlow repo (`chrisdonahue/ddc`) for training; there is no training
loop, optimizer, dataset builder, or eval-metric framework in `chrisdonahue/ddc_onset` to
remove. `tests/test_inference_only_gate.py` scans the shipped package for training/eval/dataset
tokens and asserts none, so the property stays held. The upstream `*test.py` regression files
were NOT carried over as-is; their intent is preserved in `tests/test_regression.py`.

## Device handling

`ddc_onset_infer/device.py::resolve_device` owns the device contract (constitution article
4b): `"auto"` -> cuda-if-available-else-cpu (a first-class value, not just an unset default),
`"cpu"` always honored, `"cuda"`/`"cuda:N"` honored-or-`RuntimeError` (never a silent
downgrade). Upstream took an `Optional[torch.device]` where `None` meant CPU and there was no
`"auto"` and no validation. `DDCOnsetSession` runs this check at construction, so a session
can never exist on an unhonorable device.

Verify with: `pytest tests/test_device.py -v`. Note this repo's dev box has CUDA available, so
the device tests monkeypatch `torch.cuda.is_available` to stay deterministic on any machine.

## Weights: bundled by design (documented size-based exception)

All three `.bin` files (`src/ddc_onset_infer/weights/`, ~2.5MB total) are committed to git and
shipped in the wheel/sdist -- inference runs fully offline after install with no download step.
This is a deliberate size-based exception to the runtime-download default (constitution article
4), the same class as lv-chordia's 28MB and drum-classifier-infer's 7.3MB, and smaller than
both. `config/checkpoints.toml` records each file's sha256/size/role/provenance;
`checkpoints.verify_weights()` checks the bytes, `cache_info()` reports them, and
`checkpoint_fingerprint()` reads digests without touching disk. `checkpoints.py`'s
`weight_path()` is the single owner of "where does weight X live" -- both the verifier and
`cache_info()` resolve through it, so a status check can never drift from the loader
(constitution article 4's shared-resolver rule). Do not add a runtime-download path without
updating this note, the README, `pyproject.toml`, and `checkpoints.toml` together.

Code and all weights ship under the same single **MIT** license -- no code/weights split
(verified via the upstream `LICENSE` file and `gh api repos/chrisdonahue/ddc_onset --jq
.license`, both MIT). This clean MIT-on-both pairing is the whole reason for adoption.

## Entry points

- CLI: `ddc_onset_infer/cli.py` (`ddc-onset-infer` console script) -> `detect_onsets()`;
  reads audio via soundfile (the `[cli]` extra), prints onset times one per line.
- Python API (one-shot): `ddc_onset_infer.detect_onsets` / `compute_onset_salience` -- each
  spins up a throwaway `DDCOnsetSession` per call (full model construction every call).
- Python API (resident): `ddc_onset_infer.DDCOnsetSession` -- load-once. `load()` builds the
  three components once; `infer()`/`detect_onsets()` require loaded models and reuse them.
  `release()` drops references and permits reloading; `close()` is idempotent and terminal,
  including after context exit or a body exception. `load()` and context entry on a closed
  session raise before constructing models. Status values are `unloaded`, `loaded`,
  `released`, `failed`, `closed`; failed/interrupted loads clear owned references and
  re-raise, and can be retried. Successful load clears failure/release state. Lifecycle calls
  are sequential, not thread-safe. `loaded`/`cache_info()` remain available after close.
  **The no-reload guarantee is the point of the session** (the skey/lv-chordia gap) and is proven by
  `test_session_does_not_reload_across_calls` (counts `onset._construct_models` calls -- must
  be exactly 1 across multiple infer calls). The one-shot functions call the session, so there
  is only one inference implementation (`test_one_shot_matches_session`).
- Peak primitives: `find_peaks` (all local maxima) / `threshold_peaks` -- verbatim upstream.

## Running tests

```bash
uv venv && uv pip install -e ".[dev,cli]"
pytest tests/ -v
```

The tests run on CPU without network. Covers: inference-only gate, device resolution, checkpoint
integrity, session lifecycle + no-reload proof, threshold behavior, upstream placement parity,
and a pinned onset regression on a real 8s drum clip (`tests/drums_8s.wav`, a slice of a
demucs-separated stem). The golden onset list in `test_regression.py` was recorded on torch
2.13.0 / numpy 2.5.1; onset times are exact multiples of 0.01s (frame index / 100Hz), a
discrete output safe to assert on any platform.

## Packaging / release notes

- hatchling, version single-sourced from `src/ddc_onset_infer/__about__.py`.
- The wheel target must include `weights/*.bin` and `config/checkpoints.toml` as package data
  (`[tool.hatch.build] include = [...]`) -- verified by a clean-venv wheel install
  (`python -m build`, install the wheel, `verify_weights()` + `detect_onsets()`).
- The GitHub repository is `openmirlab/ddc-onset-infer`, public with default branch `main`
  (verified via `gh api repos/openmirlab/ddc-onset-infer` on 2026-10-02). This statement does
  not establish PyPI release status. Publication remains a separate action.

## Linting

`ruff` (line-length 100, `select = ["E","F","I"]`, `ignore = ["E501"]`). The two verbatim
model modules (`spectral.py`, `cnn.py`) had only their import blocks re-sorted by ruff -- no
behavior change.

## Lifecycle repair verification

The pre-repair CPU fixture (`tests/fixtures/lifecycle_cpu.{json,npz}`) records source commit
and hashes, Python/torch/numpy/scipy/soundfile versions, torch build configuration, CPU,
thread count, real-input/zero-input hashes, and verified checkpoint hashes. It includes raw
salience and music/DDR-threshold onsets for every difficulty on `tests/drums_8s.wav` and
same-length exact silence. Its pytest guard skips explicitly on a different environment;
the existing upstream total-error bound (<2e-3), exact difficulty counts, and pinned 28
real onsets remain independent checks.

```bash
PYTHONPATH=src python tools/lifecycle_baseline.py     # exact recorded-environment replay
pytest tests/test_session.py tests/test_regression.py tests/test_lifecycle_baseline.py -v
pytest tests/ -v
ruff check .
python -m build                                   # wheel built from the sdist
```

To deliberately record a new baseline, run
`PYTHONPATH=src python tools/lifecycle_baseline.py --record --source-commit ORIGINAL_COMMIT`
in a clean original Git checkout before edits; review provenance and commit fixtures
before changing runtime code. Never regenerate merely to make a failing parity test pass.

The 2026-10-02 lifecycle repair checked `openmirlab-skills/plugins` for `ddc[-_]onset` and
`DDCOnset`: no corresponding public skills entry existed, so none needed updating.

## Continuous verification and source archives

`.github/workflows/test.yml` runs on pull requests and pushes to main with read-only
permissions and Python 3.10–3.13. It installs CPU Torch first, then `.[dev]` without an
upgrade request; an explicit CUDA-build assertion catches accidental resolver replacement.
Each version runs pytest, ruff, `python -m build` (wheel from sdist), reinstalls that wheel,
and executes `tools/installed_smoke.py` from outside the checkout against the real drum
fixture and exact silence. Failed jobs upload dependency versions, Torch environment details,
and pytest results; investigate differences before changing the existing numerical bounds.

Python 3.10 requires the conditional core `tomli` dependency for checkpoint configuration;
3.11+ uses stdlib `tomllib`. Source archives include tests, fixtures, tools, and this file
so verification can run after extraction; wheel runtime contents are unchanged. Archive
replay allows absent Git provenance for the new run, while the committed fixture preserves
the original source identity. Recording requires a clean Git checkout and an explicitly
matching full `--source-commit`; it is rejected outside Git.

To reproduce the installed-wheel smoke after installing the wheel plus the `cli` extra:

```bash
cd /tmp
python /path/to/ddc-onset-infer/tools/installed_smoke.py /path/to/ddc-onset-infer/tests/drums_8s.wav
```


## Verified ONNX and JavaScript entry

The new source is `tools/export_onnx.py` plus DOM-free `js/index.js`, `frontend.js`
and the attributed FFT. Python runtime behavior, CHALLENGE default, threshold,
weights and bundling stay unchanged. Export/ORT packages belong only to the
`onnx` tool extra. Export compares independently loaded unpatched native inference;
its staging directory is promoted only after all selected gates pass. Actual
wrong-graph tests must refuse without changing an existing artifact directory.

The owner authorized public GitHub visibility after the initial JS delivery.
Public consumers may clone a reviewed commit and copy the JS runtime/notices.
The earlier explicitly allowlisted HF source snapshot remains available. Exclude
historical recorded audio and derived lifecycle fixtures from that snapshot;
`docs/public-source.md` is its sanitized root README. Public artifacts retain the
full source SHA, public upstream SHA and public snapshot digest. Do not rewrite
old snapshots or change model pins solely because repository visibility changed.

JavaScript factory `createDDCOnset({ort,model,frontend,...})` validates finite
canonical44100Hz PCM, verifies both model/DSP SHA256 before session creation,
reuses sessions, serializes lifecycle calls, and permits reload after disposal.
Input/output tensors are disposed even after invalid output. Failed loads permit
retry. Synchronous frontend/ONNX cancellation limits are explicit in js/README.
Default HF model/DSP metadata is now pinned to
`f30b26179313a7507fced84afd1767c138993314`, verified by anonymous download. Public
source snapshots have an independently pinned revision linked in the HF model card.
No code may silently follow HF main or invent an npm release.

Verify from an environment with this source installed (or `PYTHONPATH=src`):

```sh
python -m pytest tests/onnx/test_export.py -v
node --test js/tests/*.test.js
npx --yes --package typescript tsc --noEmit --lib es2022,dom --module nodenext --moduleResolution nodenext js/index.d.ts
python tools/export_onnx.py /path/to/exported-artifacts
```

Run full Python tests, ruff, wheel-from-sdist checks and the org README gate too.
The public browser receipt must execute the actual source-copy entry, canonical
PCM through frontend/model/picker, fresh native gold, repeat inference/disposal,
load errors/integrity rejection and explicit cancellation boundaries. Publication
and the final HF pin are coordinated outside the exporter; no runtime code reads
workspace records or maintainer-local scratch paths.
