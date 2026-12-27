"""Synthetic test for the path guard - verifies guard logic and behavior.

This test verifies the guard's internal logic (_is_forbidden, _check_and_raise)
and that the monkey-patched APIs raise RuntimeError on forbidden paths.
It never touches the real cache.
"""

import os
import builtins
import json
import hashlib
import io
from pathlib import Path
import tempfile

import numpy as np
import pytest


import tests.conftest as conftest_module


class TestPathGuardLogic:
    """Tests for the core guard logic functions."""

    def test_is_forbidden_with_real_forbidden_path(self):
        """_is_forbidden returns True for paths under FORBIDDEN_PATH."""
        forbidden = Path.home() / "cache" / "negation_cxr"
        # Create a sub-path
        sub_path = conftest_module.FORBIDDEN_PATH / "subdir" / "file.txt"
        assert conftest_module._is_forbidden(sub_path) is True

    def test_is_forbidden_with_forbidden_root(self):
        """_is_forbidden returns True for the FORBIDDEN_PATH itself."""
        forbidden = conftest_module.FORBIDDEN_PATH
        assert conftest_module._is_forbidden(forbidden) is True

    def test_is_forbidden_with_allowed_path(self, tmp_path):
        """_is_forbidden returns False for paths outside FORBIDDEN_PATH."""
        allowed = tmp_path / "some" / "path.txt"
        assert conftest_module._is_forbidden(allowed) is False

    def test_coco_path_not_forbidden(self):
        """The COCO cache is allowed; only the chexpert subtree is blocked."""
        coco_path = conftest_module.FORBIDDEN_PATH.parent / "coco" / "x.npz"
        assert conftest_module._is_forbidden(coco_path) is False

    def test_is_forbidden_with_relative_path(self):
        """_is_forbidden handles relative paths correctly."""
        # A path using ~ that resolves to under the forbidden chexpert root
        rel_path = Path("~/cache/negation_cxr/chexpert/file.txt").expanduser()
        assert conftest_module._is_forbidden(rel_path) is True

    def test_check_and_raise_on_forbidden(self):
        """_check_and_raise raises RuntimeError on forbidden path."""
        forbidden = conftest_module.FORBIDDEN_PATH / "file.txt"
        with pytest.raises(RuntimeError, match="FORBIDDEN"):
            conftest_module._check_and_raise(forbidden, "test_api")

    def test_check_and_raise_allows_allowed(self, tmp_path):
        """_check_and_raise allows non-forbidden paths."""
        allowed = tmp_path / "allowed.txt"
        # Should not raise
        conftest_module._check_and_raise(allowed, "test_api")


class TestPathGuardMonkeyPatches:
    """Tests that the monkey-patched APIs block forbidden paths.

    These tests use the already-active monkey-patches from conftest import.
    They test against the REAL forbidden path (~/.cache/negation_cxr) but
    with synthetic file operations that don't actually touch real data.
    """

    def test_guard_blocks_open(self, tmp_path):
        """builtins.open raises on forbidden path."""
        # Use the real FORBIDDEN_PATH but a synthetic file path under it
        forbidden_file = conftest_module.FORBIDDEN_PATH / "synthetic_test.txt"
        # We don't actually create the file - just test the guard triggers
        with pytest.raises(RuntimeError, match="FORBIDDEN.*open"):
            open(forbidden_file)

    def test_guard_blocks_path_open(self):
        """Path.open raises on forbidden path."""
        forbidden_file = conftest_module.FORBIDDEN_PATH / "synthetic_test.txt"
        p = Path(forbidden_file)
        with pytest.raises(RuntimeError, match="FORBIDDEN.*Path.open"):
            p.open()

    def test_guard_blocks_path_read_text(self):
        """Path.read_text raises on forbidden path."""
        forbidden_file = conftest_module.FORBIDDEN_PATH / "synthetic_test.txt"
        p = Path(forbidden_file)
        with pytest.raises(RuntimeError, match="FORBIDDEN.*Path.read_text"):
            p.read_text()

    def test_guard_blocks_path_read_bytes(self):
        """Path.read_bytes raises on forbidden path."""
        forbidden_file = conftest_module.FORBIDDEN_PATH / "synthetic_test.txt"
        p = Path(forbidden_file)
        with pytest.raises(RuntimeError, match="FORBIDDEN.*Path.read_bytes"):
            p.read_bytes()

    def test_guard_blocks_json_load(self):
        """json.load raises on forbidden path."""
        forbidden_file = conftest_module.FORBIDDEN_PATH / "synthetic_test.json"
        # json.load is guarded by checking fp.name
        class FakeFile:
            name = str(forbidden_file)
        with pytest.raises(RuntimeError, match="FORBIDDEN.*json.load"):
            json.load(FakeFile())

    def test_guard_blocks_hashlib_sha256(self):
        """hashlib.sha256 raises when given a forbidden file path string."""
        forbidden_file = conftest_module.FORBIDDEN_PATH / "synthetic_test.txt"
        with pytest.raises(RuntimeError, match="FORBIDDEN.*hashlib.sha256"):
            hashlib.sha256(str(forbidden_file))

    def test_guard_blocks_np_load(self):
        """np.load raises on forbidden path."""
        forbidden_file = conftest_module.FORBIDDEN_PATH / "synthetic_test.npy"
        with pytest.raises(RuntimeError, match="FORBIDDEN.*np.load"):
            np.load(forbidden_file)

    def test_guard_blocks_os_open(self):
        """os.open raises on forbidden path."""
        forbidden_file = conftest_module.FORBIDDEN_PATH / "synthetic_test.txt"
        with pytest.raises(RuntimeError, match="FORBIDDEN.*os.open"):
            os.open(str(forbidden_file), os.O_RDONLY)

    def test_guard_allows_allowed_paths(self, tmp_path):
        """Allowed paths outside forbidden root work normally."""
        allowed_file = tmp_path / "allowed.txt"
        allowed_file.write_text("allowed")

        # These should all work without raising
        content = allowed_file.read_text()
        assert content == "allowed"

        with open(allowed_file) as f:
            f.read()

        p = Path(allowed_file)
        p.open().close()
        p.read_text()
        p.read_bytes()

        # hashlib with bytes (not path) should work
        hashlib.sha256(b"test data")

        # np.load with allowed path
        np.save(tmp_path / "test.npy", np.array([1, 2, 3]))
        np.load(tmp_path / "test.npy")

        # os.open with allowed path
        fd = os.open(str(allowed_file), os.O_RDONLY)
        os.close(fd)


class TestPathGuardWithTmpForbiddenRoot:
    """Tests that verify guard logic with a temporary forbidden root.

    These test the _is_forbidden logic directly with a monkeypatched
    FORBIDDEN_PATH, without reloading conftest (which would double-wrap).
    """

    def test_is_forbidden_respects_monkeypatched_root(self, tmp_path, monkeypatch):
        """_is_forbidden respects a monkeypatched FORBIDDEN_PATH."""
        fake_forbidden = tmp_path / "cache" / "negation_cxr"
        fake_forbidden.mkdir(parents=True)

        # Monkeypatch FORBIDDEN_PATH
        monkeypatch.setattr(conftest_module, "FORBIDDEN_PATH", fake_forbidden)

        # Test the logic directly
        forbidden_file = fake_forbidden / "test.txt"
        allowed_file = tmp_path / "allowed.txt"

        assert conftest_module._is_forbidden(forbidden_file) is True
        assert conftest_module._is_forbidden(allowed_file) is False
        assert conftest_module._is_forbidden(fake_forbidden) is True

    def test_check_and_raise_respects_monkeypatched_root(self, tmp_path, monkeypatch):
        """_check_and_raise respects a monkeypatched FORBIDDEN_PATH."""
        fake_forbidden = tmp_path / "cache" / "negation_cxr"
        fake_forbidden.mkdir(parents=True)

        monkeypatch.setattr(conftest_module, "FORBIDDEN_PATH", fake_forbidden)

        forbidden_file = fake_forbidden / "test.txt"
        allowed_file = tmp_path / "allowed.txt"

        with pytest.raises(RuntimeError, match="FORBIDDEN"):
            conftest_module._check_and_raise(forbidden_file, "test_api")

        # Should not raise
        conftest_module._check_and_raise(allowed_file, "test_api")