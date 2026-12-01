"""FlashNextAttention's graph-replay branch: under the fork's arithmetic group the QKV projection runs on a side CUDA stream
beside the sparse indexer's replay (recipe patch 0014); with the group off, or HIBANA_QSA_QKV_OVERLAP=0, the order is
upstream's (replay, then the projection: inside `Attention.forward` when dense) and no stream is made. No GPU here: the
streams, the indexer and the kernels are fakes that record the order of the calls; that the overlap gives the same bits is
a GPU matter (tests/gpu/test_overlap_bit_identity.py)."""
import contextlib
import types

import pytest
import torch

from hibana.engine import config
from hibana.model.flashnext import attention


class _Stream:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_stream(self, other):
        self.log.append(f"{self.name} waits for {other.name}")


def _layer(monkeypatch, log, *, arith, selected, mode="decode", fail=None):
    cur = _Stream("current", log)
    monkeypatch.setattr(attention.fork, "arith", lambda: arith)
    monkeypatch.setattr(attention.FlashNextAttention, "_qkv_stream", {})
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: cur)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: _Stream("side", log))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(attention.Attention, "forward", lambda self, x, ctx, x_q=None: log.append("upstream dense attention") or "dense")
    layer = object.__new__(attention.FlashNextAttention)
    layer.layer_id, layer.q_size = 3, 8

    def replay(x, ctx, token_pages):
        log.append(f"replay {token_pages}")
        if fail == "replay":
            raise RuntimeError("replay failed")
        return selected

    def qkv(x, positions, x_q=None):
        log.append(f"qkv {positions}")
        if fail == "qkv":
            raise RuntimeError("qkv failed")
        return "q", "k", "v", "gate"
    layer.indexer = types.SimpleNamespace(replay=replay, run=lambda x, ctx, token_pages: log.append("eager indexer") or selected)
    layer._qkv = qkv
    layer._sparse = lambda q, k, v, gate, sel, ctx, token_pages: log.append(f"sparse attention {token_pages}") or (q, k, v, gate, sel)
    layer._finish = lambda attn, gate: log.append("finish") or (attn, gate)
    layer._prefill_attention = lambda q, k, v, ctx: log.append("verify attention") or "attn"
    pool = types.SimpleNamespace(write=lambda layer_id, pages, k, v: log.append(f"kv write {pages}"), cache=lambda layer_id: "cache",
                                 scales=lambda layer_id: None)
    wrapper = types.SimpleNamespace(run=lambda q, cache, kv_cache_sf=None: log.append("decode attention") or types.SimpleNamespace(view=lambda *s: "attn"))
    ctx = types.SimpleNamespace(mode=mode, out_pages="out pages", pages="pages", rope="rope", verify_steps=0, kv_pool=pool, decode_wrapper=wrapper,
                                extras=types.SimpleNamespace(qsa_seqs=None, qsa_members="members"))
    x = types.SimpleNamespace(is_cuda=True, device="cuda:0", shape=(2, 16))
    return layer, x, ctx


FORK = ["side waits for current", "qkv rope"]


def test_sparse_rows_project_beside_the_replay_and_join_before_attention(monkeypatch):
    log = []
    layer, x, ctx = _layer(monkeypatch, log, arith=True, selected=("pages", "counts"))
    assert layer.forward(x, ctx) == ("q", "k", "v", "gate", ("pages", "counts"))
    assert log == FORK + ["replay out pages", "current waits for side", "sparse attention out pages"], log


def test_dense_decode_rows_take_the_shared_tail_after_the_join(monkeypatch):
    """The dense tail on the projection already made: the write and the attention `Attention.decode` runs after its own."""
    log = []
    layer, x, ctx = _layer(monkeypatch, log, arith=True, selected=None)
    assert layer.forward(x, ctx) == ("attn", "gate")
    assert log == FORK + ["replay out pages", "current waits for side", "kv write out pages", "decode attention", "finish"], log


def test_dense_verify_rows_take_the_shared_tail_after_the_join(monkeypatch):
    log = []
    layer, x, ctx = _layer(monkeypatch, log, arith=True, selected=None, mode="verify")
    assert layer.forward(x, ctx) == ("attn", "gate")
    assert log == FORK + ["replay pages", "current waits for side", "verify attention", "finish"], log


@pytest.mark.parametrize("fail, ran", [("replay", ["qkv rope", "replay out pages"]), ("qkv", ["qkv rope"])])
def test_the_side_stream_is_joined_when_either_side_raises(monkeypatch, fail, ran):
    log = []
    layer, x, ctx = _layer(monkeypatch, log, arith=True, selected=None, fail=fail)
    with pytest.raises(RuntimeError, match=f"{fail} failed"):
        layer.forward(x, ctx)
    assert log == ["side waits for current"] + ran + ["current waits for side"], log


@pytest.mark.parametrize("arith, overlap", [(False, True), (True, False)])
def test_upstream_order_without_the_arithmetic_group_or_with_the_switch_off(monkeypatch, arith, overlap):
    for selected, want in ((("pages", "counts"), ["replay out pages", "qkv rope", "sparse attention out pages"]),
                           (None, ["replay out pages", "upstream dense attention"])):
        log = []
        layer, x, ctx = _layer(monkeypatch, log, arith=arith, selected=selected)
        with config.using(config.EngineConfig(qsa_qkv_overlap=overlap)):
            layer.forward(x, ctx)
        assert log == want, log
        assert attention.FlashNextAttention._qkv_stream == {}


def test_a_cpu_call_takes_upstream_order(monkeypatch):
    log = []
    layer, x, ctx = _layer(monkeypatch, log, arith=True, selected=None)
    x.is_cuda = False
    assert layer.forward(x, ctx) == "dense"
    assert log == ["replay out pages", "upstream dense attention"], log


def test_the_eager_path_is_not_overlapped(monkeypatch):
    log = []
    layer, x, ctx = _layer(monkeypatch, log, arith=True, selected=("pages", "counts"))
    ctx.extras.qsa_seqs = [(0, 2, 0)]
    layer.forward(x, ctx)
    assert log == ["qkv rope", "eager indexer", "sparse attention out pages"], log


def test_the_switch_parses_default_on_and_zero_off():
    from hibana.engine.config import EngineConfig
    assert EngineConfig().qsa_qkv_overlap and EngineConfig.from_env({}).qsa_qkv_overlap
    assert EngineConfig.from_env({"HIBANA_QSA_QKV_OVERLAP": "1"}).qsa_qkv_overlap
    assert not EngineConfig.from_env({"HIBANA_QSA_QKV_OVERLAP": "0"}).qsa_qkv_overlap
