"""Filesystem anchors for ddc_onset_infer's bundled data.

The trained weights ship inside the installed package (``weights/*.bin``) rather than being
downloaded at runtime -- see this repo's README "Model weights" section and CLAUDE.md for
the size-based bundling exception (constitution article 4). ``WEIGHTS_DIR`` is the single
owner of "where do the bundled weights live"; every loader reads from it, nothing
recomputes that path independently.

Reads: pathlib
"""

import pathlib

LIB_DIR = pathlib.Path(__file__).resolve().parent

WEIGHTS_DIR = pathlib.Path(LIB_DIR, "weights")

# Repo-root test data directory, only present in a source checkout (not in an installed
# wheel). None once installed -- tests that need it skip rather than fail.
_REPO_DIR = LIB_DIR.parent.parent if (LIB_DIR.parent.parent / "tests").is_dir() else None
TEST_DATA_DIR = None if _REPO_DIR is None else pathlib.Path(_REPO_DIR, "tests")
