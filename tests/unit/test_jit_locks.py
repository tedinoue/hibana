"""Torch extension lock recovery (recipe patch 0009, as ported): an abandoned FileBaton is removed only when no
process holds it. A load prints only when it removed a lock or waits for one, and passes the caller's `verbose` on.

The probe cases follow the recipe's bench/forum-followups-20261129/kernel_probe_fixture.py.
"""
import errno
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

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


def test_load_recovers_an_abandoned_lock_and_says_so(tmp_path, monkeypatch, capfd):
    calls = []
    _stub_torch_load(monkeypatch, calls)
    (tmp_path / "lock").touch()  # left by a compile killed mid-build
    assert jit.load(name="hibana_fixture_ext", sources=["x.cu"], verbose=False, build_directory=str(tmp_path)) == "hibana_fixture_ext"
    assert not (tmp_path / "lock").exists()
    assert calls == [("hibana_fixture_ext", {"sources": ["x.cu"], "verbose": False, "build_directory": str(tmp_path)})]
    assert capfd.readouterr().out.strip() == f"torch extension {tmp_path.name}: removed abandoned lock"


def test_load_honours_the_callers_verbose_and_is_quiet_without_a_lock(tmp_path, monkeypatch, capfd):
    # it forced verbose=True onto torch's load and printed a line for every load (outside review, 2026-12-01)
    calls = []
    _stub_torch_load(monkeypatch, calls)
    jit.load(name="hibana_fixture_ext", verbose=False, build_directory=str(tmp_path))
    jit.load(name="hibana_fixture_ext", build_directory=str(tmp_path))
    assert capfd.readouterr().out == ""
    jit.load(name="hibana_fixture_ext", verbose=True, build_directory=str(tmp_path))
    assert "torch extension hibana_fixture_ext: checking build cache" in capfd.readouterr().out
    assert [kwargs.get("verbose") for _, kwargs in calls] == [False, None, True]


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


@pytest.mark.parametrize("code", [errno.EACCES, errno.EINVAL, errno.EOPNOTSUPP])
def test_probe_leaves_a_lock_it_cannot_check_to_torch(tmp_path, monkeypatch, capsys, code):
    # another user's lock file (EACCES), or a filesystem with no leases (EINVAL, EOPNOTSUPP: NFS, FUSE, some overlayfs):
    # not an error that aborts the load. The lock stays and torch's own load waits on it (outside review, 2026-12-01).
    baton = tmp_path / "lock"
    baton.touch()

    def no_lease(fd, cmd, arg=0):
        raise OSError(code, os.strerror(code))
    monkeypatch.setattr(jit.fcntl, "fcntl", no_lease)
    assert jit._remove_unheld_lock(baton) == 0
    assert baton.exists()
    assert "removed" not in capsys.readouterr().out


def test_probe_leaves_a_lock_it_may_not_open_to_torch(tmp_path, monkeypatch):
    baton = tmp_path / "lock"  # torch creates it 0755: another user cannot open it for writing
    baton.touch()

    def denied(path, flags, *args, **kwargs):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
    monkeypatch.setattr(jit.os, "open", denied)
    assert jit._remove_unheld_lock(baton) == 0
    assert baton.exists()


def test_probe_still_reports_a_held_lock_as_busy(tmp_path, monkeypatch):
    baton = tmp_path / "lock"
    baton.touch()

    def held(fd, cmd, arg=0):
        raise OSError(errno.EAGAIN, os.strerror(errno.EAGAIN))
    monkeypatch.setattr(jit.fcntl, "fcntl", held)
    assert jit._remove_unheld_lock(baton) == jit._BUSY and baton.exists()


def test_probe_does_not_take_a_lock_out_from_under_its_owners_release(tmp_path):
    # torch's FileBaton.release() closes its fd and THEN removes the file. A probe that lands between the two sees a
    # lock nobody holds; if it unlinks at once, the owner's os.remove raises FileNotFoundError (outside review, 2026-12-01).
    from torch.utils.file_baton import FileBaton
    extension = tmp_path / "hibana_fixture_ext"
    extension.mkdir()
    owner = FileBaton(str(extension / "lock"))
    assert owner.try_acquire()
    os.close(owner.fd)  # release(), first half
    probe = subprocess.Popen([sys.executable, "-B", "-m", "hibana.kernels.jit", owner.lock_file_path], stdout=subprocess.PIPE, text=True)
    time.sleep(jit._SETTLE / 2)  # the probe has the lease by now and is still inside its settle wait
    os.remove(owner.lock_file_path)  # release(), second half: FileNotFoundError if the probe took the file
    out, _ = probe.communicate(timeout=30)
    assert (probe.returncode, out.strip()) == (0, "")  # gone by its owner's hand: nothing removed, nothing to wait for
