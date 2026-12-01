"""Flash-Next's GDN verify: under the fork's arithmetic group the z, b and a projections run on a side CUDA stream beside
in_qkv and the verify convolution (recipe patch 0016), joined before the recurrence reads them; with the group off, with
HIBANA_GDN_CONV_OVERLAP=0, or when a projection does not take its 3-bit copy, the order is upstream's and no stream is
made. And `w3._workspace`: one split-K workspace per CUDA stream under the arithmetic group, one per device otherwise.
No GPU here: the streams and kernels are fakes that record the order of the calls; that the overlap gives the same bits
is a GPU matter (tests/gpu/test_overlap_bit_identity.py)."""
import contextlib
import types

import pytest
import torch

from hibana.engine import config
from hibana.kernels import w3
from hibana.model import gdn as parent
from hibana.model.flashnext import gdn


class _Stream:
    def __init__(self, name, log, handle=0):
        self.name, self.log, self.cuda_stream = name, log, handle

    def wait_stream(self, other):
        self.log.append(f"{self.name} waits for {other.name}")


class _T:
    """A tensor stand-in: a name and a shape that survive reshape."""
    is_cuda, device, shape = True, "cuda:0", (2, 16)

    def __init__(self, name):
        self.name = name

    def reshape(self, *shape):
        return self

    contiguous = reshape


def _layer(monkeypatch, log, *, arith, fail=None, three_bit=True, window=False):
    cur = _Stream("current", log)
    monkeypatch.setattr(gdn.fork, "arith", lambda: arith)
    monkeypatch.setattr(gdn.FlashNextGdn, "_side", {})
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: cur)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: _Stream("side", log))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(w3, "quant_groups", lambda flat: log.append("quantize input") or ("xq", "xs"))
    monkeypatch.setattr(w3, "w3_linear", lambda xq, weight, xs: log.append(f"3-bit {weight}") or _T(weight))

    def convolve(mixed_qkv, *args, **kwargs):
        log.append(f"convolution of {mixed_qkv.name}")
        if fail == "convolution":
            raise RuntimeError("convolution failed")
        return _T("conv")

    def recurrence(**kw):
        log.append(f"recurrence with a={kw['a']} b={kw['b']}")
        return "core"

    def window_verify(layout, views, q, k, v, a, b, *args, **kwargs):
        log.append(f"window recurrence with a={a} b={b} norm={kwargs['norm'].name}")
        return "window core"
    monkeypatch.setattr(parent, "verify_convolve", convolve)
    monkeypatch.setattr(parent, "fused_sigmoid_gating_delta_rule_update", recurrence)
    monkeypatch.setattr(parent, "window_verify", window_verify)
    layer = object.__new__(gdn.FlashNextGdn)
    layer.layer_id, layer.conv_dim, layer.conv_weight, layer.A_log, layer.dt_bias = 0, 16, None, None, None
    layer.in_qkv = types.SimpleNamespace(w3="in_qkv", out_features=16, _uses_w3=lambda rows: three_bit)
    layer.in_z = types.SimpleNamespace(w3="in_z", out_features=8, _uses_w3=lambda rows: three_bit)

    def ba(x):
        log.append("b and a")
        if fail == "ba":
            raise RuntimeError("ba failed")
        return "b", "a"
    layer._project_ba = ba
    layer._split_heads = lambda conv: ("q", "k", "v")
    layer._window_norm = lambda z: z
    layer._finish = lambda core, z, t, verify=False: log.append(f"finish with z={z.name}") or core
    layer._window_out = lambda core, z, t, verify=False: log.append(f"window out with z={z.name}") or core
    pool = types.SimpleNamespace(conv={0: None}, ssm={0: None})
    if window:
        pool.window = types.SimpleNamespace(layout=None, layer={0: None})
    ring = {"ring_k": None, "ring_u": None, "ring_g": None}
    ctx = types.SimpleNamespace(verify_steps=2, verify_rows_seq=None, verify_rows_pos=None, state_pool=pool, seq_slots=None,
                                verify_conv_windows={0: None}, cu_seqlens=None, inter_ssm={}, verify_scratch=None,
                                verify_replay={0: ring} if window else {})
    return layer, _T("x"), ctx


UPSTREAM = ["quantize input", "3-bit in_qkv", "3-bit in_z", "b and a", "convolution of in_qkv"]
OVERLAP = ["quantize input", "side waits for current", "3-bit in_z", "b and a", "3-bit in_qkv", "convolution of in_qkv", "current waits for side"]


def test_z_b_a_project_beside_the_convolution_and_join_before_the_recurrence(monkeypatch):
    log = []
    layer, x, ctx = _layer(monkeypatch, log, arith=True)
    assert layer.verify(x, ctx) == "core"
    assert log == OVERLAP + ["recurrence with a=a b=b", "finish with z=in_z"], log


def test_the_quantized_pool_joins_before_the_window_recurrence(monkeypatch):
    log = []
    layer, x, ctx = _layer(monkeypatch, log, arith=True, window=True)
    assert layer.verify(x, ctx) == "window core"
    assert log == OVERLAP + ["window recurrence with a=a b=b norm=in_z", "window out with z=in_z"], log


@pytest.mark.parametrize("fail, ran", [("ba", ["3-bit in_z", "b and a"]),
                                       ("convolution", ["3-bit in_z", "b and a", "3-bit in_qkv", "convolution of in_qkv"])])
def test_the_side_stream_is_joined_when_a_projection_or_the_convolution_raises(monkeypatch, fail, ran):
    log = []
    layer, x, ctx = _layer(monkeypatch, log, arith=True, fail=fail)
    with pytest.raises(RuntimeError, match=f"{fail} failed"):
        layer.verify(x, ctx)
    assert log == ["quantize input", "side waits for current"] + ran + ["current waits for side"], log


@pytest.mark.parametrize("arith, overlap", [(False, True), (True, False)])
@pytest.mark.parametrize("window", [False, True])
def test_upstream_order_without_the_arithmetic_group_or_with_the_switch_off(monkeypatch, arith, overlap, window):
    log = []
    layer, x, ctx = _layer(monkeypatch, log, arith=arith, window=window)
    with config.using(config.EngineConfig(gdn_conv_overlap=overlap)):
        layer.verify(x, ctx)
    tail = ["window recurrence with a=a b=b norm=in_z", "window out with z=in_z"] if window else ["recurrence with a=a b=b", "finish with z=in_z"]
    assert log == UPSTREAM + tail, log
    assert gdn.FlashNextGdn._side == {}


def test_projections_without_their_three_bit_copies_stay_in_order(monkeypatch):
    """The FP8 GEMM's workspace is one per device: those calls are not overlapped."""
    log = []
    layer, x, ctx = _layer(monkeypatch, log, arith=True, three_bit=False)
    layer.in_qkv = lambda x: log.append("fp8 in_qkv") or _T("in_qkv")
    layer.in_qkv._uses_w3 = lambda rows: False
    layer.in_z = lambda x: log.append("fp8 in_z") or _T("in_z")
    layer.in_z._uses_w3 = lambda rows: False
    layer.verify(x, ctx)
    assert log == ["fp8 in_qkv", "fp8 in_z", "b and a", "convolution of in_qkv", "recurrence with a=a b=b", "finish with z=in_z"], log
    assert gdn.FlashNextGdn._side == {}


def test_the_parent_verify_is_unchanged_by_the_hook():
    """`after_conv` defaults to nothing: every other caller of `_verify_core` runs as before."""
    import inspect
    assert inspect.signature(parent.GatedDeltaNet._verify_core).parameters["after_conv"].default is None


class _Device:
    def __init__(self, kind):
        self.type = kind


@pytest.fixture
def workspaces(monkeypatch):
    made = []
    monkeypatch.setattr(w3, "_WORKSPACE", {})
    monkeypatch.setattr(torch, "empty", lambda n, dtype=None, device=None: made.append(n) or types.SimpleNamespace(numel=lambda: n))
    monkeypatch.setattr(torch, "zeros", lambda n, dtype=None, device=None: types.SimpleNamespace(numel=lambda: n))
    return made


def test_one_workspace_per_stream_under_the_arithmetic_group(monkeypatch, workspaces):
    streams = {"now": _Stream("current", [], handle=0)}
    monkeypatch.setattr(w3.fork, "arith", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: streams["now"])
    device = _Device("cuda")
    main = w3._workspace(device, 100, 10)
    assert w3._workspace(device, 100, 10)[0] is main[0]
    streams["now"] = _Stream("side", [], handle=7)
    side = w3._workspace(device, 100, 10)
    assert side[0] is not main[0] and side[1] is not main[1]
    streams["now"] = _Stream("another object on the same handle", [], handle=7)
    assert w3._workspace(device, 100, 10)[0] is side[0]
    assert w3._workspace(device, (8 << 20) + 1, 10)[0] is not side[0]  # growth replaces that stream's only
    streams["now"] = _Stream("current", [], handle=0)
    assert w3._workspace(device, 100, 10)[0] is main[0]
    assert set(w3._WORKSPACE) == {(device, 0), (device, 7)}


def test_one_workspace_per_device_upstream_and_on_cpu(monkeypatch, workspaces):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: pytest.fail("upstream does not ask for the stream"))
    monkeypatch.setattr(w3.fork, "arith", lambda: False)
    device = _Device("cuda")
    assert w3._workspace(device, 100, 10)[0] is w3._workspace(device, 100, 10)[0]
    assert set(w3._WORKSPACE) == {device}
    monkeypatch.setattr(w3.fork, "arith", lambda: True)
    cpu = _Device("cpu")
    w3._workspace(cpu, 100, 10)
    assert set(w3._WORKSPACE) == {device, cpu}


def test_the_switch_parses_default_on_and_zero_off():
    from hibana.engine.config import EngineConfig
    assert EngineConfig().gdn_conv_overlap and EngineConfig.from_env({}).gdn_conv_overlap
    assert EngineConfig.from_env({"HIBANA_GDN_CONV_OVERLAP": "1"}).gdn_conv_overlap
    assert not EngineConfig.from_env({"HIBANA_GDN_CONV_OVERLAP": "0"}).gdn_conv_overlap
