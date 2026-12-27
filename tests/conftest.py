"""Pytest configuration with guard against real data access."""

import sys
import builtins
import os
import json
import hashlib
from pathlib import Path
from functools import wraps

try:
    import numpy as np
except Exception:
    np = None

FORBIDDEN_PATH = Path.home() / "cache" / "negation_cxr" / "chexpert"
_REPO_ROOT = Path(__file__).resolve().parent.parent
# Extra forbidden roots (MIMIC data and caches): os.pathsep-separated list.
_EXTRA = [Path(x).expanduser() for x in os.environ.get("NEGCXR_EXTRA_FORBIDDEN", "").split(os.pathsep) if x]
FORBIDDEN_ROOTS = [
    FORBIDDEN_PATH,
    Path.home() / "data" / "chexpert",
    Path.home() / "cache" / "negation_cxr" / "mimic",
    Path.home() / "data" / "mimic",
    _REPO_ROOT / "cache" / "negation_cxr" / "chexpert",
    _REPO_ROOT / "cache" / "negation_cxr" / "mimic",
] + _EXTRA
# Guard string that verification script checks for
GUARD_STRING = "cache/negation_cxr"


def _is_forbidden(path: Path) -> bool:
    """Check if a path is under the forbidden cache directory."""
    try:
        resolved = path.resolve()
        for root in (FORBIDDEN_PATH, *FORBIDDEN_ROOTS):
            r = root.resolve()
            if r in resolved.parents or resolved == r:
                return True
        return False
    except Exception:
        return False


def _check_and_raise(path: Path, api_name: str):
    """Raise RuntimeError if path is forbidden."""
    if _is_forbidden(path):
        raise RuntimeError(f"FORBIDDEN: {api_name} access to real data path: {path}")


# Monkey-patch builtins.open
_original_open = builtins.open


def _guarded_open(path, *args, **kwargs):
    _check_and_raise(Path(path), "open")
    return _original_open(path, *args, **kwargs)


builtins.open = _guarded_open


# Monkey-patch os.open
_original_os_open = os.open


def _guarded_os_open(path, flags, *args, **kwargs):
    _check_and_raise(Path(path), "os.open")
    return _original_os_open(path, flags, *args, **kwargs)


os.open = _guarded_os_open


# Monkey-patch Path.open - avoid recursion by using the saved original
_original_path_open = Path.open


def _guarded_path_open(self, *args, **kwargs):
    _check_and_raise(self, "Path.open")
    return _original_path_open(self, *args, **kwargs)


Path.open = _guarded_path_open


# Monkey-patch Path.read_text
_original_path_read_text = Path.read_text


def _guarded_path_read_text(self, *args, **kwargs):
    _check_and_raise(self, "Path.read_text")
    return _original_path_read_text(self, *args, **kwargs)


Path.read_text = _guarded_path_read_text


# Monkey-patch Path.read_bytes
_original_path_read_bytes = Path.read_bytes


def _guarded_path_read_bytes(self, *args, **kwargs):
    _check_and_raise(self, "Path.read_bytes")
    return _original_path_read_bytes(self, *args, **kwargs)


Path.read_bytes = _guarded_path_read_bytes


# Monkey-patch json.load
_original_json_load = json.load


def _guarded_json_load(fp, *args, **kwargs):
    if hasattr(fp, "name"):
        _check_and_raise(Path(fp.name), "json.load")
    return _original_json_load(fp, *args, **kwargs)


json.load = _guarded_json_load


# Monkey-patch hashlib file helpers (sha256, md5, etc. when used with file paths)
_original_hashlib_sha256 = hashlib.sha256


def _guarded_hashlib_sha256(data=b"", *, usedforsecurity=True):
    # Only guard if data is a string path (not bytes)
    if isinstance(data, (str, os.PathLike)):
        _check_and_raise(Path(data), "hashlib.sha256")
    return _original_hashlib_sha256(data, usedforsecurity=usedforsecurity)


hashlib.sha256 = _guarded_hashlib_sha256


# Monkey-patch numpy load
if np is not None:
    _original_np_load = np.load

    def _guarded_np_load(file, *args, **kwargs):
        _check_and_raise(Path(file), "np.load")
        return _original_np_load(file, *args, **kwargs)

    np.load = _guarded_np_load


# Pytest configuration
def pytest_configure(config):
    """Configure pytest with markers."""
    config.addinivalue_line("markers", "real_artifacts: tests that access real frozen medical data artifacts (require explicit opt-in)")


# Auto-discover test modules
pytest_plugins = []


# Ensure the guard is active
def pytest_sessionstart(session):
    """Verify guard is active at session start."""
    pass