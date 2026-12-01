# SPDX-License-Identifier: Apache-2.0
"""The MTP head's 3-bit routed experts on disk: the launcher's cache is built when missing, a user's file is not."""
import os
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from hibana import fork
from hibana.engine import config
from hibana.model.flashnext import mtp
from hibana.model.flashnext.mtp import FlashNextMtpHead

E, I, H = 2, 128, 128
P = "mtp.layers.0"


@pytest.fixture
def pack(tmp_path, monkeypatch):
    """Pack a tiny checkpoint's experts on the CPU, the cache under tmp_path/results."""
    names = [f"{P}.mlp.experts.gate_up_proj", f"{P}.mlp.experts.down_proj"]
    save_file({names[0]: torch.randn(E, 2 * I, H).to(torch.bfloat16), names[1]: torch.randn(E, H, I).to(torch.bfloat16)},
              str(tmp_path / "m.safetensors"))
    w = SimpleNamespace(snap=tmp_path, _map={n: "m.safetensors" for n in names})
    t = SimpleNamespace(num_experts=E, moe_intermediate_size=I, hidden_size=H, model_revision="abcdef0123456789")
    monkeypatch.setenv("HIBANA_RESULTS", str(tmp_path / "results"))
    monkeypatch.delenv("HIBANA_MTP_W3_EXPERTS_PATH", raising=False)
    monkeypatch.setattr(fork, "draft", lambda: True)

    def pack():
        monkeypatch.setattr(config, "_installed", None)  # the engine reads the environment once: here, as set by now
        return FlashNextMtpHead._load_or_pack_w3_experts(w, P, torch.device("cpu"), t)
    return pack


def test_two_processes_packing_at_once_write_their_own_temporary_file(pack, tmp_path, monkeypatch):
    cache = tmp_path / "results" / "w3-checkpoints" / "mtp-experts-w3-abcdef012345-v1.pt"
    written, save = [], torch.save
    monkeypatch.setattr(torch, "save", lambda obj, path, *a, **k: (written.append(str(path)), save(obj, path, *a, **k))[1])
    for pid in (101, 202):  # two tensor-parallel ranks, neither finding the cache
        monkeypatch.setattr(os, "getpid", lambda pid=pid: pid)
        pack()
        assert cache.is_file()
        cache.unlink()
    assert len(written) == 2 and written[0] != written[1]
    assert list(cache.parent.iterdir()) == []  # each temporary was renamed into place


@pytest.mark.parametrize("parent", ["", "no-such-directory"])
def test_a_missing_file_at_the_users_path_is_an_error(pack, tmp_path, monkeypatch, parent):
    """Not stock weights re-quantized and saved under the mistyped name (or torch.save's RuntimeError for its directory)."""
    missing = tmp_path / parent / "mistyped-w3exp.pt"
    monkeypatch.setenv("HIBANA_MTP_W3_EXPERTS_PATH", str(missing))
    with pytest.raises(FileNotFoundError, match="mistyped-w3exp.pt"):
        pack()
    assert not missing.exists()


def test_the_users_file_is_loaded(pack, tmp_path, monkeypatch):
    stock = pack()
    built = tmp_path / "results" / "w3-checkpoints" / "mtp-experts-w3-abcdef012345-v1.pt"
    monkeypatch.setenv("HIBANA_MTP_W3_EXPERTS_PATH", str(built.rename(tmp_path / "mine.pt")))
    assert torch.equal(pack().planes13, stock.planes13) and not built.exists()


def test_fork_off_reads_none_of_the_head_settings_the_fork_added(pack, tmp_path, monkeypatch):
    """HIBANA_FORK=off serves upstream, which has no distilled head and no 3-bit experts, whatever the environment holds."""
    monkeypatch.setattr(fork, "draft", lambda: False)
    monkeypatch.setenv("HIBANA_MTP_WEIGHTS", str(tmp_path / "body.pt"))
    monkeypatch.setenv("HIBANA_MTP_W3_EXPERTS", "1")
    monkeypatch.setenv("HIBANA_MTP_W3_EXPERTS_PATH", str(tmp_path / "absent.pt"))
    monkeypatch.setattr(config, "_installed", None)
    assert config.current().mtp_weights == str(tmp_path / "body.pt") and config.current().mtp_w3_experts  # set, and not read
    assert mtp._draft_setting("mtp_weights", "") == "" and mtp._draft_setting("mtp_w3_experts", False) is False
    pack()  # the default cache, not the path: no FileNotFoundError
    assert (tmp_path / "results" / "w3-checkpoints" / "mtp-experts-w3-abcdef012345-v1.pt").is_file()
    monkeypatch.setattr(fork, "draft", lambda: True)
    assert mtp._draft_setting("mtp_weights", "") == str(tmp_path / "body.pt") and mtp._draft_setting("mtp_w3_experts", False) is True


def test_the_head_reads_its_fork_settings_through_the_gate():
    import inspect
    source = inspect.getsource(mtp.FlashNextMtpHead)
    assert "os.environ.get(\"HIBANA_MTP_" not in source and "current().mtp_" not in source
    assert source.count("_draft_setting(\"mtp_") == 3
