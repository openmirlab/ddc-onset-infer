# Changelog

All notable changes to `ddc-onset-infer` are documented here.

## [Unreleased]

### Fixed
- Loading works on torch 2.14+, which refuses the bundled weights' legacy (pre-1.6)
  format under `weights_only=True`. Each file's sha256 is now checked against
  `checkpoints.toml` before it is loaded with `weights_only=False`; the files stay
  upstream's original bytes, and a mismatching file never reaches `torch.load`.

### Changed
- The owner made the source repository public. Document Git source-copy installs;
  retain earlier sanitized HF archives and unchanged immutable model/DSP pins.

### Added
- Immutable HF model/DSP defaults and source-card installation guidance; final
  source archive identity remains separate from the model revision.
- Verified staged ONNX exporter and exact browser DSP constants, with independent
  unpatched-reference comparisons and a real corrupted-graph refusal regression.
- Standalone native ES-module DDC onset entry with declarations, integrity checks,
  lazy model reuse, disposal/reload, failure retry and explicit abort boundaries.
- Initial public source-snapshot installation documentation, before the later
  GitHub visibility change; no npm package or model behavior change was required.


- Correct README installation guidance for the current Git-only distribution of `ddc-onset-infer`.

### Fixed
- Declare the conditional `tomli` dependency needed to read checkpoint configuration on
  Python 3.10.
- `DDCOnsetSession.close()` now permanently closes the session, including on context exit;
  use `release()` when models should be unloaded and loaded again later. Closed sessions
  reject `load()` and context re-entry before model construction.
- Failed or interrupted loads now clear owned model references, report `"failed"`, preserve
  the original exception, and permit retry. Successful loading remains load-once.
- Added committed CPU parity fixtures across all difficulty settings on real percussion
  and exact silence, with numerical-environment guards and checkpoint provenance.

### Added
- Read-only CI for Python 3.10–3.13: CPU tests and lint, wheel-from-sdist builds, and real
  model inference from the installed wheel, with diagnostics retained on failure.
- Tests, fixtures, and verification tools in source archives; wheel contents are unchanged.

## [0.1.0] - 2026-07-20

Initial openmirlab adoption of [chrisdonahue/ddc_onset](https://github.com/chrisdonahue/ddc_onset)
(the Dance Dance Convolution onset CNN), reprovided as an inference-only package.

### Added
- **Load-once session** `DDCOnsetSession` with `load()` / `infer()` / `detect_onsets()` /
  `release()` / `close()` / `status` / `cache_info()` and context-manager support. The model
  is constructed once per session and reused across calls (proven by a no-reload test).
- **Music-calibrated onset threshold** `MUSIC_ONSET_THRESHOLD = 0.20`, exposed as a
  first-class parameter on `detect_onsets(...)` and the session. Upstream shipped only the
  Dance-Dance-Revolution game cutoffs (~0.289); the new default is documented honestly as a
  reasonable starting point tuned on one small onset database, not an optimized universal
  value.
- **Explicit device contract** `resolve_device("auto" | "cpu" | "cuda" | "cuda:N")` --
  `"auto"` resolves to CUDA-if-available-else-CPU as a first-class value; an unhonorable
  explicit CUDA request raises rather than silently downgrading (constitution article 4b).
- **Weight integrity + provenance** `config/checkpoints.toml` recording sha256, size, role,
  license (MIT), and provenance for all three bundled weight files, plus
  `checkpoints.verify_weights()` / `cache_info()` / `checkpoint_fingerprint()`.
- One-shot free functions `detect_onsets(audio, sr, ...)` and
  `compute_onset_salience(audio, sr, ...)`, the `find_peaks` / `threshold_peaks` primitives,
  and a `ddc-onset-infer` CLI.
- Test suite from zero: inference-only gate, device resolution, session lifecycle +
  no-reload proof, threshold behavior, weight-checksum verification, upstream feature-parity
  regression, and a pinned onset-detection regression on a real percussion clip.

### Changed
- **Package renamed** `ddc_onset` -> `ddc_onset_infer` (PyPI `ddc-onset-infer`), src-layout,
  per constitution article 1. All internal imports updated.
- **Packaging** migrated from bare `setup.py` to hatchling + `pyproject.toml`, with the
  bundled weights and checkpoint config included as package data in both wheel and sdist.
- **Dependency range pinned and justified** (constitution article 3): upstream's uncapped
  `numpy`, `torch>=1.9.0` replaced with `torch>=2.0`, `numpy>=2.2.6`, `scipy>=1.13` (scipy
  promoted to a core dependency -- `find_peaks` requires it). Verified working through torch
  2.9.x / numpy 2.x on Python 3.13. `resampy` and `soundfile` moved to optional extras.
- `device` on the public API is now a string honoring the `"auto"`/`"cpu"`/`"cuda:N"`
  contract, replacing upstream's `Optional[torch.device]` (where `None` meant CPU).

### Notes
- Weights remain **bundled in-repo** (MIT, ~2.5MB total) -- a deliberate, documented
  size-based exception to the runtime-download default (see README "Model weights").
- Onset detection accuracy is unchanged from upstream; the model weights and architecture are
  byte-for-byte the original.
