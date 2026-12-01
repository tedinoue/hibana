"""Which decode-sized `HyperConnection.mix` calls take the fork's fused CUDA mix (HIBANA_HYPER_MIX_CUDA): the fork's
arithmetic group only, and never more rows than the kernel serves (16). The kernels are stubbed: this runs on a CPU."""
from types import SimpleNamespace

import pytest
import torch

from hibana import fork
from hibana.engine import config
from hibana.kernels import flashnext_fused, hyper_mix_cuda
from hibana.model.flashnext.hyper import HyperConnection


def route(monkeypatch, rows: int, setting: str | None, arith: bool) -> str:
    monkeypatch.setattr(fork, "arith", lambda: arith)
    if setting is None:
        monkeypatch.delenv("HIBANA_HYPER_MIX_CUDA", raising=False)
    else:
        monkeypatch.setenv("HIBANA_HYPER_MIX_CUDA", setting)
    monkeypatch.setattr(config, "_installed", None)  # the engine reads the environment once: here, at the first current()
    monkeypatch.setattr(flashnext_fused, "gate_mean", lambda *a, **k: "upstream")
    monkeypatch.setattr(hyper_mix_cuda, "hyper_mix_fp8_cuda", lambda *a, **k: "fork")
    linear = lambda *a, **k: None  # noqa: E731
    linear.out_features, linear.scale, linear.w3, linear.weight = 320, torch.ones(1), None, None
    h = SimpleNamespace(fused=True, hc=4, hidden=8, down=linear, up=linear, _wide=lambda rows: False)
    return HyperConnection.mix(h, None, (torch.zeros(rows, 32), None))[0]


@pytest.mark.parametrize("rows,setting,arith,expected", [
    (4, "16", True, "fork"), (16, "16", True, "fork"), (17, "16", True, "upstream"), (4, None, True, "upstream"),
    (16, "64", True, "fork"), (17, "64", True, "upstream"), (64, "64", True, "upstream"),  # the kernel serves 16 rows at most
    (4, "16", False, "upstream"), (16, "64", False, "upstream"),  # HIBANA_FORK=off, or a profile without the arithmetic group
])
def test_the_fused_cuda_mix_serves_the_arithmetic_group_up_to_16_rows(monkeypatch, rows, setting, arith, expected):
    assert route(monkeypatch, rows, setting, arith) == expected
