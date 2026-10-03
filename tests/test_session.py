"""Load-once session lifecycle (constitution article 4a).

The load-bearing test here is `test_session_does_not_reload_across_calls`: it counts calls to
the model-construction path and proves a loaded session builds the model exactly once, no
matter how many infer()/detect_onsets() calls follow. This is the exact gap that shipped
undetected in skey-infer and lv-chordia (a session whose load() secretly reloaded per call) --
"a session class existing by name is not evidence of load-once."
"""

from __future__ import annotations

import numpy as np
import pytest

import ddc_onset_infer.onset as onset_mod
from ddc_onset_infer import DDCOnsetSession

SR = 44100


def _synthetic_audio(seconds: float = 2.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.standard_normal(int(SR * seconds)).astype(np.float32) * 0.1


def _count_construct(monkeypatch) -> dict:
    calls = {"n": 0}
    real = onset_mod._construct_models

    def counting(device):
        calls["n"] += 1
        return real(device)

    monkeypatch.setattr(onset_mod, "_construct_models", counting)
    return calls


def test_session_does_not_reload_across_calls(monkeypatch):
    calls = _count_construct(monkeypatch)
    audio = _synthetic_audio()

    session = DDCOnsetSession(device="cpu").load()
    assert calls["n"] == 1

    session.infer(audio, SR)
    session.detect_onsets(audio, SR)
    session.infer(audio, SR)

    assert calls["n"] == 1, "infer()/detect_onsets() must never rebuild the model"
    session.release()


def test_load_is_idempotent(monkeypatch):
    calls = _count_construct(monkeypatch)
    session = DDCOnsetSession(device="cpu")
    session.load()
    session.load()
    assert calls["n"] == 1


def test_status_transitions():
    session = DDCOnsetSession(device="cpu")
    assert session.status == "unloaded"
    assert not session.loaded
    session.load()
    assert session.status == "loaded"
    assert session.loaded
    session.release()
    assert session.status == "released"
    assert not session.loaded


def test_infer_before_load_raises():
    session = DDCOnsetSession(device="cpu")
    with pytest.raises(RuntimeError, match="not loaded"):
        session.infer(_synthetic_audio(), SR)


def test_detect_after_release_raises():
    session = DDCOnsetSession(device="cpu").load()
    session.release()
    with pytest.raises(RuntimeError, match="not loaded"):
        session.detect_onsets(_synthetic_audio(), SR)


def test_context_manager_loads_and_closes():
    with DDCOnsetSession(device="cpu") as session:
        assert session.loaded
        session.infer(_synthetic_audio(), SR)
    assert not session.loaded
    assert session.status == "closed"
    with pytest.raises(RuntimeError, match="closed"):
        session.load()


def test_session_reloadable_after_release(monkeypatch):
    calls = _count_construct(monkeypatch)
    session = DDCOnsetSession(device="cpu").load()
    session.release()
    session.load()
    assert calls["n"] == 2


def test_one_shot_matches_session(monkeypatch):
    """The throwaway-session free function must agree exactly with a held session -- proof the
    two API layers share one inference implementation."""
    audio = _synthetic_audio()
    from ddc_onset_infer import compute_onset_salience, detect_onsets

    with DDCOnsetSession(device="cpu") as session:
        sal_session = session.infer(audio, SR)
        onsets_session = session.detect_onsets(audio, SR, threshold=0.2)

    sal_oneshot = compute_onset_salience(audio, SR, device="cpu")
    onsets_oneshot = detect_onsets(audio, SR, device="cpu", threshold=0.2)

    assert np.array_equal(sal_session, sal_oneshot)
    assert onsets_session == onsets_oneshot


def test_cache_info_from_session():
    session = DDCOnsetSession(device="cpu")
    info = session.cache_info()
    assert info["bundled"] is True
    assert len(info["files"]) == 3


def test_bad_dtype_rejected():
    session = DDCOnsetSession(device="cpu").load()
    with pytest.raises(TypeError, match="float32"):
        session.infer(np.zeros(SR, dtype=np.float64), SR)


def test_multichannel_rejected():
    session = DDCOnsetSession(device="cpu").load()
    with pytest.raises(ValueError, match="mono"):
        session.infer(np.zeros((SR, 2), dtype=np.float32), SR)


def _assert_no_models(session):
    assert session._extract is None
    assert session._normalize is None
    assert session._place is None
    assert not session.loaded


@pytest.mark.parametrize("initially_loaded", [False, True])
def test_close_is_terminal_and_idempotent(monkeypatch, initially_loaded):
    calls = _count_construct(monkeypatch)
    session = DDCOnsetSession(device="cpu")
    assert calls["n"] == 0, "construction must remain lazy"
    if initially_loaded:
        session.load()
    before_close = calls["n"]
    cache_before = session.cache_info()
    session.close()
    session.close()
    session.release()
    assert session.status == "closed"
    _assert_no_models(session)
    assert session.cache_info() == cache_before
    with pytest.raises(RuntimeError, match="closed"):
        session.load()
    with pytest.raises(RuntimeError, match="closed"):
        with session:
            pytest.fail("a closed session must not enter a context")
    assert calls["n"] == before_close, "closed guard must run before construction"
    for infer in (session.infer, session.detect_onsets):
        with pytest.raises(RuntimeError, match="not loaded"):
            infer(_synthetic_audio(), SR)
    assert calls["n"] == before_close


def test_context_body_error_closes_session():
    session = DDCOnsetSession(device="cpu")
    error = ValueError("body failed")
    with pytest.raises(ValueError) as caught:
        with session:
            raise error
    assert caught.value is error
    assert session.status == "closed"
    _assert_no_models(session)
    with pytest.raises(RuntimeError, match="closed"):
        session.load()


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("initially_released", [False, True])
def test_failed_load_cleans_owned_references_and_can_retry(monkeypatch, error_type,
                                                          initially_released):
    session = DDCOnsetSession(device="cpu")
    if initially_released:
        session.load()
        session.release()
    calls = 0
    real = onset_mod._construct_models
    failure = error_type("construction interrupted")

    def fail_once(device):
        nonlocal calls
        calls += 1
        if calls == 1:
            # Simulate partial ownership before construction fails; none may survive.
            session._extract = object()
            session._normalize = object()
            session._place = object()
            raise failure
        return real(device)

    monkeypatch.setattr(onset_mod, "_construct_models", fail_once)
    with pytest.raises(error_type) as caught:
        session.load()
    assert caught.value is failure
    assert session.status == "failed"
    _assert_no_models(session)
    for infer in (session.infer, session.detect_onsets):
        with pytest.raises(RuntimeError, match="not loaded"):
            infer(_synthetic_audio(), SR)
    assert calls == 1
    assert session.load() is session
    assert session.status == "loaded"
    session.load()
    session.infer(_synthetic_audio(), SR)
    assert calls == 2, "successful retry must remain load-once"
    session.close()
