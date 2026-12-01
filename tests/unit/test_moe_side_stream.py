"""MoeLayer's shared expert on a side CUDA stream (HIBANA_FORK=on, fast/throughput): the join back into the current stream
must also happen when the routed experts raise, or the side stream is still reading the layer's input while the caller
unwinds and frees it (outside review, 2026-12-01). No GPU here: the streams are fakes that record the order of the calls;
the real overlap is a GPU matter (tests/gpu)."""
import contextlib
import types

import pytest
import torch

from hibana.model.flashnext import moe


class _Stream:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_stream(self, other):
        self.log.append(f"{self.name} waits for {other.name}")


def _layer(monkeypatch, log, fail):
    cur = _Stream("current", log)
    monkeypatch.setattr(moe.fork, "arith", lambda: True)
    monkeypatch.setattr(moe.MoeLayer, "_side", {})
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: cur)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: _Stream("side", log))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    layer = object.__new__(moe.MoeLayer)
    layer.w3 = None
    layer.route = lambda x, ctx: ("ids", "weights")
    layer.shared_gate_up = lambda x: log.append("shared expert starts") or x
    layer.shared_down = lambda h, act: "shared"

    def routed(x, ids, weights):
        log.append("routed experts")
        if fail:
            raise RuntimeError("routed experts failed")
        return "routed"
    layer.routed = routed
    x = types.SimpleNamespace(is_cuda=True, device="cuda:0")
    x.contiguous = lambda: x
    return layer, x


def test_the_side_stream_is_joined_when_the_routed_experts_raise(monkeypatch):
    log = []
    layer, x = _layer(monkeypatch, log, fail=True)
    with pytest.raises(RuntimeError, match="routed experts failed"):
        layer(x, None)
    assert log == ["side waits for current", "shared expert starts", "routed experts", "current waits for side"], log


def test_the_normal_path_joins_exactly_once(monkeypatch):
    from hibana.kernels import flashnext_fused
    log = []
    layer, x = _layer(monkeypatch, log, fail=False)
    monkeypatch.setattr(flashnext_fused, "moe_combine", lambda routed, shared, x, gate: (routed, shared))
    layer.shared_gate_vec = None
    assert layer(x, None) == ("routed", "shared")
    assert log == ["side waits for current", "shared expert starts", "routed experts", "current waits for side"], log
