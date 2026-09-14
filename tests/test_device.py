"""Device-resolution contract (constitution article 4b).

CUDA availability is monkeypatched so these tests are deterministic on any machine (this
package's own dev box happens to have CUDA; CI does not). The contract:
- "auto" resolves to cuda-if-available-else-cpu, as a first-class value;
- "cpu" is always honored;
- an explicit CUDA request that cannot be honored RAISES, never silently downgrades.
"""

from __future__ import annotations

import pytest
import torch

from ddc_onset_infer.device import resolve_device


def test_cpu_always_resolves():
    assert resolve_device("cpu") == "cpu"


def test_auto_resolves_to_cpu_when_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"


def test_auto_resolves_to_cuda_when_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == "cuda"


def test_default_argument_is_auto(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device() == "cpu"


def test_explicit_cuda_raises_when_unavailable(monkeypatch):
    """The core article-4b guarantee: explicit cuda on a CPU-only box fails loudly."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        resolve_device("cuda")


def test_explicit_cuda_index_raises_when_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        resolve_device("cuda:1")


def test_explicit_cuda_index_out_of_range_raises(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(RuntimeError, match="only 1 CUDA device"):
        resolve_device("cuda:5")


def test_valid_cuda_index_honored_unchanged(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    assert resolve_device("cuda:2") == "cuda:2"


def test_unrecognized_device_raises_value_error():
    with pytest.raises(ValueError, match="unrecognized device"):
        resolve_device("gpu")


def test_explicit_mps_uses_unrecognized_device_rejection():
    with pytest.raises(ValueError, match="unrecognized device"):
        resolve_device("mps")


def test_session_construction_rejects_unhonorable_device(monkeypatch):
    """A session can never exist on a device that cannot be honored -- the check fires at
    construction (mirrors skey's KeySession)."""
    from ddc_onset_infer import DDCOnsetSession

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        DDCOnsetSession(device="cuda")
