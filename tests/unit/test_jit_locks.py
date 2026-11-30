"""Torch extension lock recovery (recipe patch 0009, as ported): an abandoned FileBaton is removed only when no
process holds it, and every load logs the extension name first.

The probe cases follow the recipe's bench/forum-followups-20261129/kernel_probe_fixture.py.
"""
import os
import subprocess
import sys
import threading
from pathlib import Path

from hibana.kernels import jit


def _probe(path):
    result = subprocess.run([sys.executable, "-B", "-m", "hibana.kernels.jit", str(path)],
                            capture_output=True, text=True, timeout=30)
    return result.returncode, result.stdout.strip()


def test_probe_removes_only_an_unheld_empty_lock(tmp_path):
    extension = tmp_path / "hibana_fixture_ext"
    extension.mkdir()
    baton = extension / "lock"
    baton.touch()
    with baton.open("rb"):
        assert _probe(baton) == (jit._BUSY, "")  # a live holder keeps it
        assert baton.exists()
    assert _probe(baton) == (0, "torch extension hibana_fixture_ext: removed abandoned lock")
    assert not baton.exists()
    assert _probe(baton) == (0, "")  # absent: nothing to do

    baton.write_text("unexpected content")
    assert _probe(baton)[0] not in (0, jit._BUSY) and baton.read_text() == "unexpected content"
    baton.unlink()
    sibling = extension / "existing"
    sibling.touch()
    os.link(sibling, baton)
    assert _probe(baton)[0] not in (0, jit._BUSY) and baton.stat().st_ino == sibling.stat().st_ino
    baton.unlink()
    baton.symlink_to(sibling)
    assert _probe(baton)[0] not in (0, jit._BUSY) and baton.is_symlink() and sibling.is_file()


def _stub_torch_load(monkeypatch, calls):
    from torch.utils import cpp_extension
    monkeypatch.setattr(cpp_extension, "load", lambda *, name, **kwargs: calls.append((name, kwargs)) or name)


def test_load_logs_the_name_and_recovers_an_abandoned_lock(tmp_path, monkeypatch, capfd):
    calls = []
    _stub_torch_load(monkeypatch, calls)
    (tmp_path / "lock").touch()  # left by a compile killed mid-build
    assert jit.load(name="hibana_fixture_ext", sources=["x.cu"], verbose=False, build_directory=str(tmp_path)) == "hibana_fixture_ext"
    assert not (tmp_path / "lock").exists()
    assert calls == [("hibana_fixture_ext", {"sources": ["x.cu"], "verbose": True, "build_directory": str(tmp_path)})]
    out = capfd.readouterr().out
    assert "torch extension hibana_fixture_ext: checking build cache" in out
    assert "removed abandoned lock" in out


def test_load_waits_for_a_live_lock_owner(tmp_path, monkeypatch, capfd):
    calls = []
    _stub_torch_load(monkeypatch, calls)
    baton = tmp_path / "lock"
    baton.touch()
    holder = baton.open("rb")
    done = threading.Event()
    thread = threading.Thread(target=lambda: (jit.load(name="hibana_fixture_live", build_directory=str(tmp_path)), done.set()))
    thread.start()
    try:
        assert not done.wait(2.5)  # the probe saw a holder and keeps waiting
        assert baton.exists() and calls == []
    finally:
        holder.close()
    thread.join(30)
    assert done.is_set() and len(calls) == 1
    assert "torch extension hibana_fixture_live: waiting for live lock owner" in capfd.readouterr().out


def test_every_torch_extension_loads_through_the_lock_check():
    root = Path(jit.__file__).resolve().parents[1]
    direct = [p.relative_to(root).as_posix() for p in root.rglob("*.py")
              if p.name != "jit.py" and "cpp_extension import load" in p.read_text()]
    assert direct == []
