"""Explicit device resolution for ddc_onset_infer.

Upstream's ``compute_onset_salience(audio, sr, device=None, ...)`` took an
``Optional[torch.device]`` and treated ``None`` as "run on CPU" -- there was no ``"auto"``
sentinel, no way to say "pick a GPU if one exists" with a plain string, and no validation
that an explicitly-requested CUDA device actually existed (it would have failed deep inside
torch with an opaque error). This module is the one owner of the device contract for the
whole package, honoring constitution article 4b:

- ``"auto"`` resolves to ``"cuda"`` if CUDA is available, else ``"cpu"`` -- explicitly, as a
  first-class value a caller can pass, not merely the behavior of leaving an argument unset.
- ``"cpu"`` is always honored (CPU is always available).
- ``"cuda"`` / ``"cuda:N"`` is honored exactly, or the call raises ``RuntimeError`` -- it is
  never silently downgraded to CPU or to a different CUDA index. A caller who wrote
  ``device="cuda:1"`` gets ``cuda:1`` or a clear error, never a quiet substitution they would
  have to discover by noticing the wrong hardware ran.

Reads: torch
"""

from __future__ import annotations


def resolve_device(device: str = "auto") -> str:
    """Resolve a device request string to a concrete torch device string.

    :param device: One of ``"auto"``, ``"cpu"``, ``"cuda"``, or ``"cuda:N"``. ``"auto"`` is
        the only value whose resolution depends on the machine; every other value is either
        honored exactly or rejected.
    :return: A concrete device string usable in ``torch.device(...)`` -- ``"cpu"`` or a
        specific ``"cuda"`` / ``"cuda:N"``. ``"auto"`` never leaks through; it is resolved
        here to ``"cuda"`` or ``"cpu"``.
    :raises RuntimeError: if ``device`` requests CUDA and CUDA is unavailable, or names a
        CUDA index that does not exist. An unhonorable explicit request is a hard failure,
        not a fallback.
    :raises ValueError: if ``device`` is not one of the recognized forms.
    """
    if device == "auto":
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cpu":
        return device

    if device == "cuda" or device.startswith("cuda:"):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                f"ddc_onset_infer received device={device!r} but CUDA is not available in "
                "this process. This is a hard failure, not a fallback -- pass device='cpu' "
                "or device='auto' if that is what you want."
            )
        if ":" in device:
            index = int(device.split(":", 1)[1])
            if index >= torch.cuda.device_count():
                raise RuntimeError(
                    f"ddc_onset_infer received device={device!r} but only "
                    f"{torch.cuda.device_count()} CUDA device(s) are visible in this process."
                )
        return device

    raise ValueError(
        f"ddc_onset_infer received an unrecognized device {device!r}; expected 'auto', "
        "'cpu', 'cuda', or 'cuda:N'."
    )
