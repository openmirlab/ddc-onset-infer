"""★ Onset-detection facade and load-once session -- the package's main front door.

Wraps the three model components (SpectrogramExtractor -> SpectrogramNormalizer ->
PlacementCNN) into two API layers over one shared inference implementation:

- ``DDCOnsetSession`` -- a load-once lifecycle session. ``load()`` constructs the three
  modules exactly once for a device; ``infer(audio, sr)`` returns the raw 100Hz onset-salience
  curve; ``detect_onsets(audio, sr, threshold=...)`` returns onset times in seconds. This is
  the path for a resident process detecting onsets repeatedly -- the models are built once and
  reused across every call (proven by tests/test_session.py's no-reload test).
- One-shot free functions ``compute_onset_salience`` / ``detect_onsets`` -- each spins up a
  throwaway session per call (full model construction every time), for scripts that run once.

The music threshold (``MUSIC_ONSET_THRESHOLD``, default 0.20) is a first-class parameter on
every onset-returning path, never hardcoded -- see constants.py for its honest provenance.
There is only ONE inference implementation: the free functions call the session, so the two
API layers can never disagree (a test asserts this).

Reads: numpy · torch · .constants · .device · .spectral · .cnn
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch

from .cnn import PlacementCNN, SpectrogramNormalizer
from .constants import MUSIC_ONSET_THRESHOLD, SAMPLE_RATE, Difficulty
from .device import resolve_device
from .spectral import SpectrogramExtractor


def _construct_models(
    device: str,
) -> tuple[SpectrogramExtractor, SpectrogramNormalizer, PlacementCNN]:
    """Build and place the three (eval-mode) model components on ``device``.

    Split out as a module-level function so a session's ``load()`` calls it exactly once and
    tests can count invocations to prove no reload happens across ``infer()`` calls.
    """
    models = (SpectrogramExtractor(), SpectrogramNormalizer(), PlacementCNN())
    torch_device = torch.device(device)
    return tuple(m.eval().to(torch_device) for m in models)  # type: ignore[return-value]


def _prepare_audio(audio: np.ndarray, sr: int) -> np.ndarray:
    """Validate dtype/shape and resample to 44.1kHz if needed. The one input boundary."""
    if not isinstance(audio, np.ndarray):
        raise TypeError(f"audio must be a numpy.ndarray, got {type(audio).__name__}")
    if audio.dtype != np.float32:
        raise TypeError(f"audio must be float32, got {audio.dtype}")
    if audio.ndim != 1:
        raise ValueError(
            f"audio must be 1-D [num_samples] (mono); got shape {audio.shape}. "
            "Downmix multichannel audio to mono before calling."
        )
    if sr != SAMPLE_RATE:
        try:
            import resampy
        except ImportError as exc:
            raise ImportError(
                f"audio sample rate is {sr} but ddc_onset_infer needs {SAMPLE_RATE}Hz. "
                "Install the optional resample extra (`pip install ddc-onset-infer[resample]`) "
                "to resample automatically, or resample to 44.1kHz mono yourself before "
                "calling."
            ) from exc
        audio = resampy.resample(audio, sr, SAMPLE_RATE)
    return audio


def find_peaks(onset_salience: np.ndarray) -> np.ndarray:
    """Find all local maxima (frame indices) in an onset-salience curve.

    Moved verbatim from upstream. Returns EVERY local maximum with no salience filtering --
    apply ``threshold_peaks`` (or use ``detect_onsets``) to keep only musically-salient ones.
    """
    try:
        from scipy.signal import argrelextrema
    except ImportError as exc:
        raise ImportError(
            "scipy is required for peak finding. Install it with `pip install scipy`."
        ) from exc
    onset_salience_smoothed = np.convolve(onset_salience, np.hamming(5), "same")
    peaks = argrelextrema(onset_salience_smoothed, np.greater_equal, order=1)[0]
    return peaks


def threshold_peaks(
    onset_salience: np.ndarray, peaks: np.ndarray, threshold: float
) -> List[int]:
    """Return the subset of ``peaks`` whose salience is >= ``threshold``. Verbatim upstream."""
    return [i for i in peaks if onset_salience[i] >= threshold]


class DDCOnsetSession:
    """Load-once onset-detection session: build the model components once, reuse across calls.

    ``load()`` constructs the SpectrogramExtractor / SpectrogramNormalizer / PlacementCNN a
    single time on the chosen device; ``infer()`` and ``detect_onsets()`` then reuse them for
    any number of calls without reconstructing anything (the point of the session existing --
    proven by the no-reload test). The one-shot module functions below create a throwaway
    session per call and so re-pay construction every time.

    Usage::

        with DDCOnsetSession(device="auto") as session:      # loads on enter
            salience = session.infer(audio, sr=44100)         # raw 100Hz curve
            onsets = session.detect_onsets(audio, sr=44100)   # times in seconds

    Or explicitly::

        session = DDCOnsetSession(device="cpu").load()
        onsets = session.detect_onsets(audio, sr=44100, threshold=0.15)
        session.release()
    """

    def __init__(
        self,
        device: str = "auto",
        difficulty: Difficulty = Difficulty.CHALLENGE,
    ):
        """Construct (but do not load) a session.

        :param device: ``"auto"`` / ``"cpu"`` / ``"cuda"`` / ``"cuda:N"``. Resolved and
            validated immediately via ``resolve_device`` -- an unhonorable explicit device
            raises here, at construction, so a session can never exist on a bad device.
        :param difficulty: DDR difficulty conditioning input. ``CHALLENGE`` (the densest,
            highest-recall setting) is the right default for general onset detection; the
            other values exist only for parity with the original game model.
        """
        self.device = resolve_device(device)
        self.difficulty = difficulty
        self._extract: Optional[SpectrogramExtractor] = None
        self._normalize: Optional[SpectrogramNormalizer] = None
        self._place: Optional[PlacementCNN] = None
        self._released = False
        self._failed = False
        self._closed = False

    @property
    def loaded(self) -> bool:
        """Whether the model components are currently resident in memory."""
        return self._place is not None

    @property
    def status(self) -> str:
        """Lifecycle: unloaded, loaded, released, failed, or terminal closed."""
        if self._closed:
            return "closed"
        if self._failed:
            return "failed"
        if self.loaded:
            return "loaded"
        return "released" if self._released else "unloaded"

    def load(self) -> "DDCOnsetSession":
        """Load once, or retry a failed/released session; closed sessions cannot reopen."""
        if self._closed:
            raise RuntimeError("DDCOnsetSession is closed: create a new session to load models.")
        if not self.loaded:
            try:
                self._extract, self._normalize, self._place = _construct_models(self.device)
            except BaseException:
                self.release()
                self._failed = True
                raise
            self._failed = False
            self._released = False
        return self

    def _require_loaded(self) -> None:
        if not self.loaded:
            raise RuntimeError(
                "DDCOnsetSession is not loaded: call load() (or use the context manager) "
                "before infer()/detect_onsets()."
            )

    def infer(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Compute the raw onset-salience curve (float32 [num_frames], 100Hz) for ``audio``.

        :param audio: mono float32 waveform [num_samples].
        :param sr: sample rate of ``audio``; resampled to 44.1kHz if different (requires the
            optional ``resample`` extra).
        :raises RuntimeError: if the session is not loaded.
        """
        self._require_loaded()
        audio = _prepare_audio(audio, sr)
        torch_device = torch.device(self.device)
        with torch.no_grad():
            wav = torch.tensor(audio, device=torch_device).view(1, -1)
            difficulties = torch.tensor(
                [self.difficulty.value], device=torch_device, dtype=torch.int64
            )
            spectrogram = self._extract(wav)
            salience = self._place(self._normalize(spectrogram[0]), difficulties)[0]
            return salience.cpu().numpy()

    def detect_onsets(
        self,
        audio: np.ndarray,
        sr: int,
        threshold: float = MUSIC_ONSET_THRESHOLD,
    ) -> List[float]:
        """Detect onset times (seconds) in ``audio``.

        Runs the salience curve through peak-picking and keeps peaks at or above
        ``threshold``. ``threshold`` defaults to the music-calibrated ``MUSIC_ONSET_THRESHOLD``
        (0.20) -- a reasonable, corpus-tuned starting point, NOT an optimized universal value;
        sweep it per material (see constants.py). Lower it for recall, raise it for precision.

        :return: onset times in seconds, ascending.
        :raises RuntimeError: if the session is not loaded.
        """
        salience = self.infer(audio, sr)
        peaks = find_peaks(salience)
        kept = threshold_peaks(salience, peaks, threshold)
        return [frame / 100.0 for frame in kept]  # FRAME_RATE == 100

    def cache_info(self) -> dict:
        """Report bundled-weights location + integrity (delegates to checkpoints.cache_info)."""
        from .checkpoints import cache_info

        return cache_info()

    def release(self) -> None:
        """Drop the model-component references so they can be garbage-collected.

        The session can be reloaded with ``load()`` unless it has been closed.
        """
        self._extract = None
        self._normalize = None
        self._place = None
        self._released = True
        self._failed = False

    def close(self) -> None:
        """Drop model references and permanently close the session. Idempotent."""
        self._closed = True
        self.release()

    def __enter__(self) -> "DDCOnsetSession":
        return self.load()

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def compute_onset_salience(
    audio: np.ndarray,
    sr: int,
    device: str = "auto",
    difficulty: Difficulty = Difficulty.CHALLENGE,
) -> np.ndarray:
    """One-shot: raw onset-salience curve (float32 [num_frames], 100Hz) for ``audio``.

    Creates a throwaway ``DDCOnsetSession`` per call (full model construction every time);
    hold a session instead if calling repeatedly. Same name/return shape as upstream's own
    ``compute_onset_salience``, but ``device`` is now a string (``"auto"``/``"cpu"``/``"cuda"``)
    honoring the article-4b device contract instead of an ``Optional[torch.device]``.
    """
    with DDCOnsetSession(device=device, difficulty=difficulty) as session:
        return session.infer(audio, sr)


def detect_onsets(
    audio: np.ndarray,
    sr: int,
    device: str = "auto",
    threshold: float = MUSIC_ONSET_THRESHOLD,
    difficulty: Difficulty = Difficulty.CHALLENGE,
) -> List[float]:
    """One-shot: onset times in seconds for ``audio`` (throwaway session per call).

    ``threshold`` defaults to the music-calibrated ``MUSIC_ONSET_THRESHOLD`` (0.20); see
    ``DDCOnsetSession.detect_onsets`` and constants.py for its honest provenance and tuning
    guidance. Hold a ``DDCOnsetSession`` instead if detecting onsets repeatedly.
    """
    with DDCOnsetSession(device=device, difficulty=difficulty) as session:
        return session.detect_onsets(audio, sr, threshold=threshold)
