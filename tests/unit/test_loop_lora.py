"""The looped trial's LoRA hooks (`loop_adapter.LayerLora` and the `lora` branches in the GDN, attention and MoE modules), each against the adapter
authors' own `lora_delta` (the frozen sidecar reference) on tiny random weights, plus which layer objects get a LoRA attached. CPU only."""

import dataclasses
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from hibana.model.flashnext import attention as fa
from hibana.model.flashnext import gdn as fg
from hibana.model.flashnext import model as fm
from hibana.model.flashnext import moe as fmoe
from hibana.model.flashnext.loop_adapter import LayerLora, LoopAdapter
from hibana.model.flashnext.loop_plan import visit_view
from hibana.target import FLASHNEXT
from tests.unit.test_loop_adapter import META, reference

H, R = 8, 3
PFX = "pass.1.layers.16"


def lora_weights(seed, specs, prefix=PFX):
    """specs: {sub: (in_dim, out_dim)} -> sidecar-format a_t / b_eff_t entries."""
    g = np.random.default_rng(seed)
    w = {}
    for sub, (i, o) in specs.items():
        w[f"{prefix}.{sub}.a_t"] = (g.standard_normal((i, R)) * 0.5).astype(np.float32)
        w[f"{prefix}.{sub}.b_eff_t"] = (g.standard_normal((R, o)) * 0.5).astype(np.float32)
    return w


def adapter(w):
    return LoopAdapter({k: torch.from_numpy(v) for k, v in w.items()}, META)


def ref_delta(w, sub, x, prefix=PFX):
    return reference(w).lora_delta(f"{prefix}.{sub}", x.numpy())


class Lin:
    """A projection stand-in: y = x @ W^T, with the attribute the GDN reads."""

    def __init__(self, w):
        self.w = w
        self.in_features, self.out_features = w.shape[1], w.shape[0]

    def _uses_w3(self, rows):
        return False

    def __call__(self, x, act=0):
        return x.reshape(-1, x.shape[-1]) @ self.w.T


def rnd(*shape, seed=0):
    return torch.from_numpy((np.random.default_rng(seed).standard_normal(shape) * 0.5).astype(np.float32))


# ---- LayerLora itself
def test_add_fused_puts_each_delta_on_its_own_slice():
    subs = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
    w = lora_weights(1, {"self_attn.q_proj": (H, 10), "self_attn.k_proj": (H, 4), "self_attn.v_proj": (H, 4)})
    x, y = rnd(5, H, seed=2), rnd(5, 18, seed=3)
    y0 = y.clone()
    got = LayerLora(adapter(w), PFX).add_fused(subs, x, y)
    want = y0.clone()
    off = 0
    for s, width in zip(subs, (10, 4, 4)):
        want[:, off:off + width] += torch.from_numpy(ref_delta(w, s, x))
        off += width
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    assert torch.equal(y, y0) and not torch.equal(got, y0)  # the input tensor was not modified in place


def test_add_fused_with_no_lora_returns_the_same_tensor_and_a_partial_set_raises():
    x, y = rnd(5, H), rnd(5, 18)
    lora = LayerLora(adapter({}), PFX)
    assert lora.add_fused(("self_attn.q_proj",), x, y) is y
    partial = lora_weights(1, {"self_attn.q_proj": (H, 10)})
    with pytest.raises(KeyError):
        LayerLora(adapter(partial), PFX).add_fused(("self_attn.q_proj", "self_attn.k_proj"), x, y)


def test_add_fused_refuses_slices_that_do_not_cover_the_output():
    w = lora_weights(1, {"a": (H, 4), "b": (H, 4)})
    with pytest.raises(ValueError):
        LayerLora(adapter(w), PFX).add_fused(("a", "b"), rnd(5, H), rnd(5, 9))


# ---- GDN
def gdn(w):
    g = fg.FlashNextGdn.__new__(fg.FlashNextGdn)
    g.in_qkv, g.in_z = Lin(rnd(12, H, seed=10)), Lin(rnd(6, H, seed=11))
    wb, wa = rnd(2, H, seed=12), rnd(2, H, seed=13)
    g._project_ba = lambda x: (x @ wb.T, x @ wa.T)
    g.lora = LayerLora(adapter(w), PFX) if w is not None else None
    return g


GDN_SPECS = {"linear_attn.in_proj_qkv": (H, 12), "linear_attn.in_proj_z": (H, 6), "linear_attn.in_proj_b": (H, 2), "linear_attn.in_proj_a": (H, 2)}


def test_gdn_project_adds_the_four_deltas_and_is_unchanged_without_lora():
    w = lora_weights(4, GDN_SPECS)
    x = rnd(5, H, seed=5)
    plain = gdn(None)._project(x)
    looped = gdn(w)._project(x)
    for got, base, sub in zip(looped, plain, ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")):
        torch.testing.assert_close(got, base + torch.from_numpy(ref_delta(w, f"linear_attn.{sub}", x)), rtol=1e-5, atol=1e-5)
    assert all(a.shape == b.shape for a, b in zip(looped, plain))


def test_gdn_finish_adds_the_out_projection_delta(monkeypatch):
    w = lora_weights(6, {"linear_attn.out_proj": (6, H)})
    g = gdn(w)
    g.out, g.norm_weight, g.eps, g.value_dim, g.head_v_dim, g.gate_activation = Lin(rnd(H, 6, seed=14)), None, 1e-6, 6, 3, "sigmoid"
    monkeypatch.setattr(fg, "rms_norm_gated", lambda x, weight, z, eps, group_size, activation: x * torch.sigmoid(z))
    core, z = rnd(5, 6, seed=7), rnd(5, 6, seed=8)
    normed = core * torch.sigmoid(z)
    want = normed @ g.out.w.T + torch.from_numpy(ref_delta(w, "linear_attn.out_proj", normed))
    torch.testing.assert_close(g._finish(core, z, 5), want, rtol=1e-5, atol=1e-5)
    g.lora = None
    torch.testing.assert_close(g._finish(core, z, 5), normed @ g.out.w.T, rtol=1e-5, atol=1e-5)


def test_gdn_lora_decode_verify_and_window_out(monkeypatch):
    w = lora_weights(6, {**GDN_SPECS, "linear_attn.out_proj": (6, H)})
    g = gdn(w)
    g.out, g.norm_weight, g.eps, g.value_dim, g.head_v_dim, g.gate_activation = Lin(rnd(H, 6, seed=14)), None, 1e-6, 6, 3, "sigmoid"
    g.out.scale = 1.0
    g.out._uses_w3 = lambda rows: True
    # LoRA forces BF16 epilogue from window_verify (no fused W3 groups) and adds out_proj LoRA in _window_out.
    z = rnd(4, 6, seed=15)
    assert g._window_norm(z)[3] is None
    normed = rnd(4, 6, seed=16)
    want = normed @ g.out.w.T + torch.from_numpy(ref_delta(w, "linear_attn.out_proj", normed))
    torch.testing.assert_close(g._window_out(normed, z, 4, verify=True), want, rtol=1e-5, atol=1e-5)
    # Without LoRA, fused W3 groups stay enabled and _window_out stays plain.
    g.lora = None
    assert g._window_norm(z)[3] == "groups"
    torch.testing.assert_close(g._window_out(normed, z, 4, verify=True), normed @ g.out.w.T, rtol=1e-5, atol=1e-5)
    # All three modes dispatch cleanly through GatedDeltaNet.forward with a LoRA attached.
    calls = []
    monkeypatch.setattr(fg.GatedDeltaNet, "forward", lambda self, x, ctx, x_q=None: calls.append(ctx.mode) or x)
    g_l = gdn(w)
    for mode in ("prefill", "decode", "verify"):
        g_l.forward(rnd(2, H), NS(mode=mode))
    assert calls == ["prefill", "decode", "verify"]


# ---- attention
ATTN_PFX = "pass.1.layers.19"


def attn(w):
    a = fa.FlashNextAttention.__new__(fa.FlashNextAttention)
    a.qkv, a.o = Lin(rnd(18, H, seed=20)), Lin(rnd(H, 6, seed=21))
    a._split_qkv = lambda y, positions: y  # the split and rotation come after the projection
    a.num_heads, a.head_dim = 2, 3
    a.lora = LayerLora(adapter(w), ATTN_PFX) if w is not None else None
    return a


def test_attention_qkv_adds_q_k_v_deltas_on_the_fused_slices():
    w = lora_weights(9, {"self_attn.q_proj": (H, 10), "self_attn.k_proj": (H, 4), "self_attn.v_proj": (H, 4)}, ATTN_PFX)
    x = rnd(5, H, seed=22)
    base = attn(None)._qkv(x, None)
    got = attn(w)._qkv(x, None)
    want = base.clone()
    off = 0
    for sub, width in (("q_proj", 10), ("k_proj", 4), ("v_proj", 4)):
        want[:, off:off + width] += torch.from_numpy(ref_delta(w, f"self_attn.{sub}", x, ATTN_PFX))
        off += width
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_attention_finish_adds_the_o_projection_delta(monkeypatch):
    import hibana.kernels.flashnext_fused as fk
    monkeypatch.setattr(fk, "sigmoid_gate", lambda a, gate: (a * torch.sigmoid(gate)).reshape(a.shape[0], -1))  # the real kernel returns [T, H*D]
    w = lora_weights(10, {"self_attn.o_proj": (6, H)}, ATTN_PFX)
    attn_out, gate = rnd(5, 6, seed=23), rnd(5, 2, 3, seed=24)
    a = attn(w)
    gated = attn_out.view(5, 2, 3) * torch.sigmoid(gate)
    want = gated.reshape(5, 6) @ a.o.w.T + torch.from_numpy(ref_delta(w, "self_attn.o_proj", gated.reshape(5, 6), ATTN_PFX))
    torch.testing.assert_close(a._finish(attn_out, gate), want, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(attn(None)._finish(attn_out, gate), gated.reshape(5, 6) @ a.o.w.T, rtol=1e-5, atol=1e-5)


# ---- MoE
def moe(w):
    m = fmoe.MoeLayer.__new__(fmoe.MoeLayer)
    m.router = rnd(6, H, seed=30)
    m.keep, m.budget, m.topk = 0, 0, 2
    m.shared_gate_up, m.shared_down = Lin(rnd(10, H, seed=31)), Lin(rnd(H, 5, seed=32))
    m.lora = LayerLora(adapter(w), PFX) if w is not None else None
    return m


def test_router_logits_take_the_gate_lora_before_the_top_k():
    w = lora_weights(11, {"mlp.gate.lora_proj": (H, 6)})
    x = rnd(70, H, seed=33)  # more than 64 rows: the plain softmax/top-k path
    ctx = NS(mode="prefill")
    ids, weights_ = moe(w).route(x, ctx)
    logits = x @ moe(w).router.T + torch.from_numpy(ref_delta(w, "mlp.gate.lora_proj", x))
    probs = torch.softmax(logits.float(), dim=-1)
    want_w, want_ids = torch.topk(probs, 2, dim=-1)
    torch.testing.assert_close(weights_, (want_w / want_w.sum(-1, keepdim=True)).contiguous())
    assert torch.equal(ids.long(), want_ids)
    plain_ids, _ = moe(None).route(x, ctx)
    assert not torch.equal(plain_ids, ids)  # the LoRA changes the routing here, so the test can tell the two apart


def test_shared_expert_takes_gate_up_and_down_deltas(monkeypatch):
    import hibana.kernels.flashnext_fused as fk
    monkeypatch.setattr(fk, "silu_mul", lambda gu: torch.nn.functional.silu(gu[:, :5]) * gu[:, 5:])
    w = lora_weights(12, {"mlp.shared_expert.gate_proj": (H, 5), "mlp.shared_expert.up_proj": (H, 5), "mlp.shared_expert.down_proj": (5, H)})
    m = moe(w)
    x = rnd(4, H, seed=34)
    gu = x @ m.shared_gate_up.w.T
    gu[:, :5] += torch.from_numpy(ref_delta(w, "mlp.shared_expert.gate_proj", x))
    gu[:, 5:] += torch.from_numpy(ref_delta(w, "mlp.shared_expert.up_proj", x))
    act = torch.nn.functional.silu(gu[:, :5]) * gu[:, 5:]
    want = act @ m.shared_down.w.T + torch.from_numpy(ref_delta(w, "mlp.shared_expert.down_proj", act))
    torch.testing.assert_close(m._shared(x)(), want, rtol=1e-5, atol=1e-5)


# ---- which objects get a LoRA
def test_visit_view_owns_its_moe_so_a_lora_never_reaches_pass_zero():
    layer = NS(index=16, mixer=NS(layer_id=16, lora=None), moe=NS(lora=None, experts=object()))
    view = visit_view(layer, 48)
    view.mixer.lora = view.moe.lora = "L"
    assert layer.mixer.lora is None and layer.moe.lora is None
    assert view.moe.experts is layer.moe.experts


def test_build_loop_attaches_core_loras_to_extra_visits_and_coda_loras_to_the_coda(monkeypatch):
    spec = {"mlp.gate.lora_proj": (8, 6)}
    w = {}
    for prefix in ("pass.1.layers.16", "pass.1.layers.19", "coda.layers.32", "coda.layers.39"):
        w.update(lora_weights(40, spec, prefix))
    meta = dict(META, num_passes=2, core_end=32)
    ad = LoopAdapter({k: torch.from_numpy(v) for k, v in w.items()}, meta)
    monkeypatch.setattr(LoopAdapter, "from_sidecar", classmethod(lambda cls, d, dev: ad))
    monkeypatch.setattr(fm, "current", lambda: NS(loop_adapter="x", loop_cd_omega=0.0, loop_cd_ref=None))
    monkeypatch.setattr(fm, "get_tp_info", lambda: NS(size=1))
    m = fm.FlashNext.__new__(fm.FlashNext)
    target = dataclasses.replace(FLASHNEXT, loop=(16, 32, 2), hidden_size=8)
    m.target, m.device = target, torch.device("cpu")
    m.layers = [NS(index=i, mixer=NS(layer_id=i, lora=None), moe=NS(lora=None)) for i in range(48)]
    m._build_loop(target)
    lora_of = lambda vid: m.visit_layers[vid].mixer.lora
    assert lora_of(48).prefix == "pass.1.layers.16" and lora_of(51).prefix == "pass.1.layers.19"
    assert m.visit_layers[48].moe.lora is lora_of(48)
    assert lora_of(49).prefix == "pass.1.layers.17"  # an extra visit always gets its handle; the sidecar decides which projections it has
    assert lora_of(16) is None and m.layers[16].moe.lora is None  # pass 0 stays untouched
    assert m.visit_layers[32].mixer.lora.prefix == "coda.layers.32" and m.visit_layers[39].moe.lora.prefix == "coda.layers.39"
    # Base self.layers[0..47] stay 100% clean (zero coda LoRA leakage) for T=1 requests on the same model.
    assert all(l.mixer.lora is None and l.moe.lora is None for l in m.layers)
    assert m.visit_layers[33].mixer.lora is None and m.visit_layers[40].mixer.lora is None and m.visit_layers[5].mixer.lora is None
    assert m.available_loop_passes == (1, 2) and sorted(m.plans) == [2]
