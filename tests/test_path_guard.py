"""Guard must raise on forbidden roots (synthetic tmp_path only; no real data)."""
import sys
from pathlib import Path
import pytest


def _loaded_conftest():
    target = Path(__file__).resolve().with_name("conftest.py")
    for mod in list(sys.modules.values()):
        mod_file = getattr(mod, "__file__", None)
        if mod_file and Path(mod_file).resolve() == target:
            return mod
    raise RuntimeError(f"Could not locate loaded conftest module for {target}")


def test_guard_blocks_extra_root(tmp_path, monkeypatch):
    conftest = _loaded_conftest()
    fake = tmp_path / "fake_forbidden_root"
    fake.mkdir()
    f = fake / "x.txt"
    f.write_text("synthetic")  # created before the guard covers it
    monkeypatch.setattr(conftest, "FORBIDDEN_ROOTS", [fake])
    with pytest.raises(RuntimeError, match="FORBIDDEN"):
        open(f)
    with pytest.raises(RuntimeError, match="FORBIDDEN"):
        f.read_text()


def test_guard_allows_other_paths(tmp_path, monkeypatch):
    conftest = _loaded_conftest()
    fake = tmp_path / "forbidden"
    fake.mkdir()
    ok = tmp_path / "ok.txt"
    ok.write_text("fine")
    monkeypatch.setattr(conftest, "FORBIDDEN_ROOTS", [fake])
    assert ok.read_text() == "fine"
