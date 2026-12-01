"""MoeLayer's shared expert on a side CUDA stream (HIBANA_FORK=on, fast/throughput): the join back into the current stream
must also happen when the routing or the routed experts raise, or the side stream is still reading the layer's input while
the caller unwinds and frees it (outside review, 2026-12-01). The side stream starts before the routing (recipe patch 0012);
with the arithmetic group off, or HIBANA_MOE_OVERLAP=0, the order is upstream's: route, routed experts, shared expert, no
stream. No GPU here: the streams are fakes that record the order of the calls; the real overlap is a GPU matter (tests/gpu)."""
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


def _layer(monkeypatch, log, fail, arith=True, w3=False):
    """`fail`: False, "route" or "routed" (truthy: the routed experts raise, as before)."""
    cur = _Stream("current", log)
    monkeypatch.setattr(moe.fork, "arith", lambda: arith)
    monkeypatch.setattr(moe.MoeLayer, "_side", {})
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: cur)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: _Stream("side", log))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    layer = object.__new__(moe.MoeLayer)
    layer.w3 = None

    def route(x, ctx):
        log.append("route")
        if fail == "route":
            raise RuntimeError("route failed")
        return "ids", "weights"
    layer.route = route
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
    assert log == ["side waits for current", "shared expert starts", "route", "routed experts", "current waits for side"], log


def test_the_normal_path_joins_exactly_once(monkeypatch):
    from hibana.kernels import flashnext_fused
    log = []
    layer, x = _layer(monkeypatch, log, fail=False)
    monkeypatch.setattr(flashnext_fused, "moe_combine", lambda routed, shared, x, gate: (routed, shared))
    layer.shared_gate_vec = None
    assert layer(x, None) == ("routed", "shared")
    assert log == ["side waits for current", "shared expert starts", "route", "routed experts", "current waits for side"], log


def test_the_side_stream_is_joined_when_the_routing_raises(monkeypatch):
    """The shared expert is already running on the side stream when the router runs (recipe patch 0012)."""
    log = []
    layer, x = _layer(monkeypatch, log, fail="route")
    with pytest.raises(RuntimeError, match="route failed"):
        layer(x, None)
    assert log == ["side waits for current", "shared expert starts", "route", "current waits for side"], log


def _three_bit(monkeypatch, layer, log, fail=False):
    """The 3-bit branch on fakes: `w3_moe` and the pair combine record their calls."""
    from hibana.kernels import flashnext_fused, w3_moe

    def pairs(experts, x, ids, weights, pairs, pairs_bf16):
        log.append(f"routed experts (bf16 pairs: {pairs_bf16})")
        if fail:
            raise RuntimeError("routed experts failed")
        return "pairs"
    monkeypatch.setattr(w3_moe, "w3_moe", pairs)
    monkeypatch.setattr(flashnext_fused, "moe_combine_pairs", lambda pairs, ids, weights, shared, x, gate, base, experts: (pairs, shared))
    ids = types.SimpleNamespace(to=lambda dtype: types.SimpleNamespace(contiguous=lambda: "ids"))
    weights = types.SimpleNamespace(float=lambda: types.SimpleNamespace(contiguous=lambda: "weights"))
    layer.route = lambda x, ctx: log.append("route") or (ids, weights)
    layer.w3 = types.SimpleNamespace(base=0, experts=512)
    layer.shared_gate_vec = None


@pytest.mark.parametrize("rows", [1, 4096])
def test_the_three_bit_branch_overlaps_every_size_and_keeps_its_pair_format(monkeypatch, rows):
    """Ours, not the recipe's: prefill-sized calls overlap too, and they keep their BF16 pairs."""
    log = []
    layer, x = _layer(monkeypatch, log, fail=False)
    _three_bit(monkeypatch, layer, log)
    x.shape = (rows, 2560)
    assert layer(x, None) == ("pairs", "shared")
    assert log == ["side waits for current", "shared expert starts", "route", f"routed experts (bf16 pairs: {rows >= 1024})",
                   "current waits for side"], log


def test_the_three_bit_branch_joins_when_the_routed_experts_raise(monkeypatch):
    log = []
    layer, x = _layer(monkeypatch, log, fail=False)
    _three_bit(monkeypatch, layer, log, fail=True)
    x.shape = (1, 2560)
    with pytest.raises(RuntimeError, match="routed experts failed"):
        layer(x, None)
    assert log[-1] == "current waits for side" and log.count("current waits for side") == 1, log


@pytest.mark.parametrize("arith, overlap", [(False, True), (True, False)])
@pytest.mark.parametrize("three_bit", [False, True])
def test_upstream_order_without_the_arithmetic_group_or_with_the_switch_off(monkeypatch, arith, overlap, three_bit):
    """Route, routed experts, then the shared expert, and no stream is created or waited on."""
    from hibana.engine import config
    from hibana.kernels import flashnext_fused
    log = []
    layer, x = _layer(monkeypatch, log, fail=False, arith=arith)
    monkeypatch.setattr(flashnext_fused, "moe_combine", lambda routed, shared, x, gate: (routed, shared))
    layer.shared_gate_vec = None
    if three_bit:
        _three_bit(monkeypatch, layer, log)
        x.shape = (1, 2560)
    with config.using(config.EngineConfig(moe_overlap=overlap)):
        assert layer(x, None) == ("pairs" if three_bit else "routed", "shared")
    assert log == ["route", "routed experts (bf16 pairs: False)" if three_bit else "routed experts", "shared expert starts"], log
    assert moe.MoeLayer._side == {}


def test_the_switch_parses_default_on_and_zero_off():
    from hibana.engine.config import EngineConfig
    assert EngineConfig().moe_overlap and EngineConfig.from_env({}).moe_overlap
    assert EngineConfig.from_env({"HIBANA_MOE_OVERLAP": "1"}).moe_overlap
    assert not EngineConfig.from_env({"HIBANA_MOE_OVERLAP": "0"}).moe_overlap
