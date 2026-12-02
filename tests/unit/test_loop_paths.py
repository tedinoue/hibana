"""Dispatch checks for the looped trial: every mode of attention and the MoE block runs through the methods the LoRA hooks sit in, so a LoRA
cannot be skipped by a mode that takes another path. (The GDN is the exception, and it refuses decode and verify; test_loop_lora.py.) CPU only."""

from types import SimpleNamespace as NS

import pytest
import torch

import hibana.kernels.flashnext_fused as fk
from hibana.model.flashnext import attention as fa
from hibana.model.flashnext import moe as fmoe
from tests.unit.test_loop_lora import H, Lin, lora_weights, ref_delta, rnd, adapter, PFX
from hibana.model.flashnext.loop_adapter import LayerLora


class Reached(Exception):
    pass


def attention_without_indexer():
    a = fa.FlashNextAttention.__new__(fa.FlashNextAttention)
    a.indexer = None
    a.calls = []
    a._qkv = lambda x, positions, x_q=None: a.calls.append("qkv") or (_ for _ in ()).throw(Reached())
    return a


@pytest.mark.parametrize("mode", ["prefill", "verify", "decode"])
def test_every_attention_mode_projects_through_qkv(mode):
    a = attention_without_indexer()
    with pytest.raises(Reached):
        a.forward(rnd(2, H), NS(mode=mode, rope=None))
    assert a.calls == ["qkv"]


def attention_with_indexer(selected):
    """A full-attention layer as Flash-Next has them: with a sparse-attention indexer. `selected` None = every row inside the budget (dense)."""
    a = fa.FlashNextAttention.__new__(fa.FlashNextAttention)
    a.layer_id, a.q_size, a.num_kv_heads, a.head_dim = 19, 6, 1, 3
    a.calls = []
    q = rnd(2, 6, seed=70)
    a._qkv = lambda x, positions, x_q=None: a.calls.append("qkv") or (q, q, q, "gate")
    a._finish = lambda attn, gate: a.calls.append("finish") or "finished"
    a._prefill_attention = lambda q_, k, v, ctx: q_
    a.indexer = NS(run=lambda x, ctx, pages: selected, replay=lambda x, ctx, pages: selected)
    return a


def indexer_ctx(mode, seqs, members):
    pool = NS(write=lambda *args: None, cache=lambda layer: (torch.zeros(2, 1, 1, 3), torch.zeros(2, 1, 1, 3)), scales=lambda layer: None)
    return NS(mode=mode, rope=None, out_pages=None, pages=None, kv_pool=pool, verify_steps=0,
              decode_wrapper=NS(run=lambda q, cache, kv_cache_sf=None: q),
              extras=None if seqs is None and members is None else NS(qsa_seqs=seqs, qsa_members=members))


@pytest.mark.parametrize("mode", ["prefill", "verify", "decode"])
@pytest.mark.parametrize("extras", ["pooled_run", "graph_replay", "no_extras"])
@pytest.mark.parametrize("sparse", [False, True])
def test_the_indexer_branch_projects_and_finishes_through_qkv_and_finish(monkeypatch, mode, extras, sparse):
    import hibana.kernels.qsa as qsa
    monkeypatch.setattr(qsa, "sparse_attention", lambda q, k, v, ids, counts, scale, **kw: q)
    selected = (torch.zeros(2, 4, dtype=torch.int32), torch.ones(2, dtype=torch.int32)) if sparse else None
    a = attention_with_indexer(selected)
    seqs, members = {"pooled_run": (object(), None), "graph_replay": (None, object()), "no_extras": (None, None)}[extras]
    a.forward(rnd(2, H), indexer_ctx(mode, seqs, members))
    assert a.calls.count("qkv") == 1 and a.calls[-1] == "finish", a.calls  # one projection, one finish, in every branch


def test_attention_finish_is_what_prefill_and_decode_return_through():
    a = fa.FlashNextAttention.__new__(fa.FlashNextAttention)
    a.indexer, a.q_size = None, 6
    a._qkv = lambda x, positions, x_q=None: (x, x, x, "gate")
    a._finish = lambda attn, gate: ("finished", gate)
    a._prefill_attention = lambda q, k, v, ctx: q
    ctx = NS(mode="prefill", rope=None)
    assert a.forward(rnd(2, 6), ctx) == ("finished", "gate")
    ctx.mode = "verify"
    assert a.forward(rnd(2, 6), ctx) == ("finished", "gate")


def test_moe_call_uses_the_lora_shared_expert_and_the_lora_router(monkeypatch):
    """`__call__` runs `_shared` and `route` once each, in every branch, so the shared-expert LoRA and the router LoRA are always in it."""
    w = lora_weights(50, {"mlp.gate.lora_proj": (H, 6), "mlp.shared_expert.gate_proj": (H, 5), "mlp.shared_expert.up_proj": (H, 5),
                          "mlp.shared_expert.down_proj": (5, H)})
    m = fmoe.MoeLayer.__new__(fmoe.MoeLayer)
    m.router, m.keep, m.budget, m.topk, m.w3, m.shared_gate_vec = rnd(6, H, seed=60), 0, 0, 2, None, None
    m.shared_gate_up, m.shared_down = Lin(rnd(10, H, seed=61)), Lin(rnd(H, 5, seed=62))
    m.lora = LayerLora(adapter(w), PFX)
    seen = {}
    monkeypatch.setattr(fk, "silu_mul", lambda gu: torch.nn.functional.silu(gu[:, :5]) * gu[:, 5:])
    monkeypatch.setattr(fk, "moe_combine", lambda routed, shared, x, vec: seen.update(shared=shared, routed=routed) or shared)
    monkeypatch.setattr(m, "routed", lambda x, ids, weights: seen.update(ids=ids) or x)
    x = rnd(70, H, seed=63)
    m(x, NS(mode="prefill"))
    gu = x @ m.shared_gate_up.w.T
    gu[:, :5] += torch.from_numpy(ref_delta(w, "mlp.shared_expert.gate_proj", x))
    gu[:, 5:] += torch.from_numpy(ref_delta(w, "mlp.shared_expert.up_proj", x))
    act = torch.nn.functional.silu(gu[:, :5]) * gu[:, 5:]
    torch.testing.assert_close(seen["shared"], act @ m.shared_down.w.T + torch.from_numpy(ref_delta(w, "mlp.shared_expert.down_proj", act)),
                               rtol=1e-5, atol=1e-5)
    logits = x @ m.router.T + torch.from_numpy(ref_delta(w, "mlp.gate.lora_proj", x))
    assert torch.equal(seen["ids"].long(), torch.topk(torch.softmax(logits.float(), -1), 2, -1).indices)
