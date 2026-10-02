"""Replay committed CPU outputs only on their recorded numerical environment.

Reads: tools/lifecycle_baseline.py · pytest.
"""

import runpy
from pathlib import Path

import pytest
import torch


def test_exact_cpu_lifecycle_baseline():
    baseline = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/lifecycle_baseline.py"))
    threads = torch.get_num_threads()
    try:
        reason = baseline["check"]()
    finally:
        torch.set_num_threads(threads)
    if reason:
        pytest.skip(reason)
