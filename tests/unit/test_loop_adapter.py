"""The looped Flash-Next adapter math against the adapter authors' own numpy implementation (`reference/mlx_sidecar_frozen.py`, a
vendored copy of their mlx_sidecar.py whose sha256 this test pins; no downloaded file is executed) on small random weights, plus
checks that each way of getting it wrong is detected. The modeling file (`vllm_looped_qwen4_exp/layers.py:59-175`) was compared
by hand to the sidecar at 12-02: same entry and mixer structure, eps 1e-6, s_hat from the anchor's RMS; the sidecar's `gs_tanh` is
the entry's tanh(g_state) already applied (layers.py:108), and `default_t2` is folded for T=2 only (pass slot 1). CPU only."""

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from hibana.model.flashnext.loop_adapter import LoopAdapter, rms_norm_mult, streams

SIDECAR = Path(__file__).parent / "reference" / "mlx_sidecar_frozen.py"
SIDECAR_BODY_SHA256 = "5c5d9bc1411392c20ddb2bd99ea75779df57bf81d748fa6c06d9cea935d15228"  # the original file; the copy adds 3 comment lines
HC, H, R, T = 4, 8, 3, 3
LAYERS = (16, 17, 18)
META = {"num_passes": T, "core_start": 16, "core_end": 19, "hc_count": HC, "hidden_size": H, "mixer_layers": list(LAYERS),
        "mixer_source": "core_exit", "s_hat_mode": "mul_ref_rms", "loop_cd_omega": 0.0}


def weights(seed=0):
    g = np.random.default_rng(seed)
    r = lambda *s, sc=0.3: (g.standard_normal(s) * sc).astype(np.float32)
    w = {"workspace_entry.norm_s.weight": r(HC, H, sc=0.05), "workspace_entry.norm_a.weight": r(HC, H, sc=0.05),
         "workspace_entry.entry_a_t": r(2 * HC * H, R), "workspace_entry.entry_b_t": r(R, HC * H)}
    for p in range(1, T):
        w[f"pass.{p}.workspace_entry.gs_tanh"] = r(HC, H, sc=0.5)
        w[f"pass.{p}.workspace_entry.gm"] = r(HC, H, sc=0.5)
        for L in LAYERS:
            w[f"pass.{p}.mixer.{L}.one_plus_dkappa"] = 1 + r(HC, H, sc=0.1)
            w[f"pass.{p}.mixer.{L}.gamma"] = r(HC, H, sc=0.5)
            w[f"pass.{p}.layers.{L}.mlp.gate.lora_proj.a_t"] = r(H, R)
            w[f"pass.{p}.layers.{L}.mlp.gate.lora_proj.b_eff_t"] = r(R, 5)
    for L in LAYERS:
        w[f"mixer.{L}.norm.weight"] = r(HC, H, sc=0.05)
        w[f"mixer.{L}.mix_a_t"] = r(HC * H, R)
        w[f"mixer.{L}.mix_b_t"] = r(R, HC * H)
    w["coda.layers.32.out_proj.a_t"], w["coda.layers.32.out_proj.b_eff_t"] = r(H, R), r(R, H)
    return w


def reference(w):
    body = SIDECAR.read_bytes().split(b"\n", 3)[3]
    assert hashlib.sha256(body).hexdigest() == SIDECAR_BODY_SHA256, "the frozen reference was edited"
    spec = importlib.util.spec_from_file_location("mlx_sidecar_ref", SIDECAR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.MlxLoopedQwen4Adapter(w, META, backend="numpy")


def mine(w):
    return LoopAdapter({k: torch.from_numpy(v) for k, v in w.items()}, META)


def acts(seed=1, rows=5):
    g = np.random.default_rng(seed)
    return [g.standard_normal((rows, HC * H)).astype(np.float32) for _ in range(3)]


@pytest.mark.parametrize("p", [1, 2])
def test_entry_matches_the_authors_numpy(p):
    w = weights()
    anchor, s_prev, _ = acts()
    ref = reference(w).apply_workspace_entry(p, anchor, s_prev)
    got = mine(w).entry(p, torch.from_numpy(anchor), torch.from_numpy(s_prev)).numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("layer", LAYERS)
def test_mixer_matches_the_authors_numpy(p, layer):
    w = weights()
    h, s_prev, _ = acts(2)
    ref = reference(w).apply_mixer(p, layer, h, s_prev)
    got = mine(w).mixer(p, layer, torch.from_numpy(h), torch.from_numpy(s_prev)).numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_mixer_outside_the_mixer_layers_is_the_identity():
    w = weights()
    h, s_prev, _ = acts(3)
    assert mine(w).mixer(1, 15, torch.from_numpy(h), torch.from_numpy(s_prev)).equal(torch.from_numpy(h))


def test_lora_matches_and_a_missing_one_is_none():
    w = weights()
    x = np.random.default_rng(4).standard_normal((5, H)).astype(np.float32)
    ref = reference(w).lora_delta("pass.1.layers.16.mlp.gate.lora_proj", x)
    got = mine(w).lora("pass.1.layers.16.mlp.gate.lora_proj", torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
    coda = mine(w).lora("coda.layers.32.out_proj", torch.from_numpy(x))
    np.testing.assert_allclose(coda.numpy(), reference(w).lora_delta("coda.layers.32.out_proj", x), rtol=1e-5, atol=1e-5)
    assert mine(w).lora("pass.1.layers.16.mlp.gate", torch.from_numpy(x)) is None  # the NAME TRAP: the key is `mlp.gate.lora_proj`


def test_the_output_keeps_the_streams_dtype():
    w = weights()
    anchor, s_prev, _ = (torch.from_numpy(a).to(torch.bfloat16) for a in acts())
    assert mine(w).entry(1, anchor, s_prev).dtype == torch.bfloat16
    assert mine(w).mixer(1, 16, anchor, s_prev).dtype == torch.bfloat16


# ---- traps: the test must notice each of them (a trap sprung changes the answer beyond the tolerance) ----
def test_trap_norm_offset_is_detected():
    """Using the zero-centred weight as the multiplier (forgetting the +1) is a different function."""
    anchor, s_prev, _ = acts()
    w = weights()
    ref = reference(w).apply_workspace_entry(1, anchor, s_prev)
    sprung = mine(w)
    sprung.mult = lambda key: sprung.w[key].float().reshape(HC, H)  # the multiplier is w, not 1 + w
    bad = sprung.entry(1, torch.from_numpy(anchor), torch.from_numpy(s_prev)).numpy()
    assert not np.allclose(bad, ref, rtol=1e-3, atol=1e-3)


def test_trap_entry_concat_order_is_detected():
    """[ns | na] is the sidecar's order; swapping the halves of the entry matrix must fail the comparison."""
    anchor, s_prev, _ = acts()
    w = weights()
    ref = reference(w).apply_workspace_entry(1, anchor, s_prev)
    w2 = dict(w)
    a = w["workspace_entry.entry_a_t"]
    w2["workspace_entry.entry_a_t"] = np.concatenate([a[HC * H:], a[:HC * H]], axis=0)
    bad = mine(w2).entry(1, torch.from_numpy(anchor), torch.from_numpy(s_prev)).numpy()
    assert not np.allclose(bad, ref, rtol=1e-3, atol=1e-3)


def test_trap_mixer_source_is_detected():
    """The mixer reads the previous pass's output, not the stream it is mixing."""
    w = weights()
    h, s_prev, _ = acts(2)
    ref = reference(w).apply_mixer(1, 16, h, s_prev)
    bad = mine(w).mixer(1, 16, torch.from_numpy(h), torch.from_numpy(h)).numpy()
    assert not np.allclose(bad, ref, rtol=1e-3, atol=1e-3)


def test_norm_helper_shapes():
    x = torch.randn(3, HC * H)
    out = rms_norm_mult(streams(x, HC, H), torch.ones(HC, H))
    assert out.shape == (3, HC, H) and torch.allclose(out.pow(2).mean(-1), torch.ones(3, HC), atol=1e-3)


@pytest.mark.parametrize("rms_mode", ["global", "per_stream"])
def test_loop_cd_matches_the_authors_numpy(rms_mode):
    w = weights()
    meta = dict(META, loop_cd_omega=0.15, loop_cd_rms_mode=rms_mode)
    s_final, s_ref, _ = acts(7)
    ref_ad = reference(w)
    ref_ad.loop_cd_omega = 0.15
    ref_ad.loop_cd_rms_mode = rms_mode
    ref = ref_ad.apply_loop_cd(s_final, s_ref)
    ad = LoopAdapter({k: torch.from_numpy(v) for k, v in w.items()}, meta)
    got = ad.loop_cd(torch.from_numpy(s_final), torch.from_numpy(s_ref)).numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
    # omega=0 is the exact identity; BF16 dtype is preserved
    s_bf = torch.from_numpy(s_final).to(torch.bfloat16)
    r_bf = torch.from_numpy(s_ref).to(torch.bfloat16)
    assert ad.loop_cd(s_bf, r_bf, omega=0.0) is s_bf
    assert ad.loop_cd(s_bf, r_bf, omega=0.15).dtype == torch.bfloat16
