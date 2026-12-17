"""Run provenance for the replication archive.

Every experiment writes its artefact through `dump`, which records the library
version, the git commit, whether the code differed from that commit, and the
full run configuration alongside the results, so a reported number can be
traced to the code and seeds that produced it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

REQUIRED_VERSION = "1.4.2"

# What counts as code when asking whether the tree is modified.  The outputs
# under results/ are rewritten by every run and are deliberately left out.
CODE_PATHS = ("certproj", "experiments", "run_all.sh")

__all__ = ["assert_version", "git_commit", "git_dirty", "dump"]

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_STAMP = None            # (commit, dirty), frozen at the first call


def _git(*args) -> str:
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL,
                                   cwd=_ROOT).decode()


def _stamp():
    """Commit and state of the code, read once and kept: a commit made while
    a long stage runs must not relabel the output of that stage."""
    global _STAMP
    if _STAMP is None:
        try:
            commit = _git("rev-parse", "HEAD").strip()
        except Exception:
            commit = "unknown"
        try:
            dirty = bool(_git("status", "--porcelain", "--untracked-files=all",
                              "--", *CODE_PATHS).strip())
        except Exception:
            dirty = None
        _STAMP = (commit, dirty)
    return _STAMP


def assert_version() -> str:
    """Fail loudly if the library is not the pinned version.  Also freezes
    the commit and the state of the tree, so call it first in every script."""
    from . import __version__
    if __version__ != REQUIRED_VERSION:
        raise RuntimeError(
            f"certproj {REQUIRED_VERSION} is required to reproduce the "
            f"reported numbers; found {__version__}")
    _stamp()
    return __version__


def git_commit() -> str:
    """Commit of the code, as it was when first asked."""
    return _stamp()[0]


def git_dirty():
    """True if a file under certproj/, experiments/ or run_all.sh differs from
    the commit or is untracked; None if git cannot tell.  A run with True is
    not reproducible from the recorded commit."""
    return _stamp()[1]


def dump(path: str, rows, config: dict) -> None:
    """Write results plus provenance, creating the results directory."""
    from . import __version__
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "certproj_version": __version__,
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "python": sys.version.split()[0],
        "config": config,
        "results": rows,
    }
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=1)
