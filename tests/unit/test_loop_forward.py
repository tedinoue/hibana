"""`FlashNext._looped_forward` control flow with fake layers and a fake adapter: the order of calls, what each layer receives as `normed` and
`then`, which tensors the adapter's entry and mixers get, and which pass feeds a feature tap. CPU only, no weights."""

import dataclasses
from types import SimpleNamespace as NS

import torch

from hibana.model.flashnext import model as fm
from hibana.model.flashnext.loop_plan import visit_plan, visit_view
from hibana.target import FLASHNEXT


class FakeLayer:
    def __init__(self, index, log):
        self.index, self.log = index, log
        self.mixer = NS(layer_id=index)
        self.moe = NS(lora=None)
        self.ple = None

    def forward(self, hyper, input_ids, ctx, eos, normed=None, then=None):
        self.log.append(("layer", self.index, self.mixer.layer_id, normed, None if then is None else then.index))
        return hyper + 1, ("normed", self.index, self.mixer.layer_id)  # +1 per layer so the adapter's inputs can be told apart


class FakeAdapter:
    def __init__(self, log):
        self.log = log

    def entry(self, p, anchor, s_prev):
        self.log.append(("entry", p, anchor.flatten()[0].item(), s_prev.flatten()[0].item()))
        return anchor * 100 + p

    def mixer(self, p, layer, h, s_prev):
        self.log.append(("mixer", p, layer, h.flatten()[0].item(), s_prev.flatten()[0].item()))
        return h + 1000

    def loop_cd(self, s_final, s_ref, omega=None):
        self.log.append(("loop_cd", omega, s_final.flatten()[0].item(), s_ref.flatten()[0].item()))
        return s_final + 50000


def model(passes, log):
    m = fm.FlashNext.__new__(fm.FlashNext)
    m.target = dataclasses.replace(FLASHNEXT, loop=(16, 32, passes))
    m.eos = 0
    m.layers = [FakeLayer(i, log) for i in range(48)]
    m.plan = visit_plan(48, m.target.loop)
    m.visit_layers = list(m.layers) + [visit_view(m.layers[s.index], s.vid) for s in m.plan if s.kind == "layer" and s.p > 0]
    m.loop_adapter = FakeAdapter(log)
    return m


def run(monkeypatch, passes, features=()):
    log = []
    m = model(passes, log)
    ctx = NS(feature_request=NS(layers=set(features)))
    out = {}
    monkeypatch.setattr(fm, "fk", NS(stream_mean=lambda hyper, hc, h: ("mean", hyper.item())))
    final = m._looped_forward(torch.zeros(1), None, ctx, out)
    return log, final, out


def test_order_of_calls_for_two_passes(monkeypatch):
    log, _, _ = run(monkeypatch, 2)
    layers = [e for e in log if e[0] == "layer"]
    assert [e[1] for e in layers] == list(range(32)) + list(range(16, 32)) + list(range(32, 48))
    assert [e[2] for e in layers] == list(range(32)) + list(range(48, 64)) + list(range(32, 48))  # extra visits run on virtual ids
    assert [e[0] for e in log[:32]] == ["layer"] * 32 and log[32][0] == "entry"
    assert [e[0] for e in log[33:65]] == ["mixer", "layer"] * 16


def test_no_stale_norm_or_fusion_across_an_adapter_edit(monkeypatch):
    log, _, _ = run(monkeypatch, 2)
    # layer 31 of pass 0 is followed by the entry: it must not fuse into layer 16, and layer 16 (extra) starts with normed None
    l31 = [e for e in log if e[0] == "layer" and e[1] == 31 and e[2] == 31][0]
    assert l31[4] is None
    first_extra = [e for e in log if e[0] == "layer" and e[2] == 48][0]
    assert first_extra[3] is None
    # every extra layer is preceded by a mixer, so it receives normed None; each fuses into nothing (the next step is a mixer),
    # except the last (visit 63), whose next step is the coda's layer 32 with no edit between
    for e in log:
        if e[0] == "layer" and 48 <= e[2] < 64:
            assert e[3] is None and (e[4] is None) == (e[2] != 63)
    # inside the plain stretches fusion is intact: layer 5 hands its norm to layer 6 and is told layer 6 follows
    l5, l6 = [e for e in log if e[0] == "layer" and e[1] in (5, 6) and e[2] < 48]
    assert l5[4] == 6 and l6[3] == ("normed", 5, 5)
    # the last extra layer's successor is the coda's layer 32; no edit between, so the norm carries over and fusion resumes
    # (the last extra layer is told the next plan step is layer 32 only if no edit follows: here none does, so it is fused)
    last_extra = [e for e in log if e[0] == "layer" and e[2] == 63][0]
    l32 = [e for e in log if e[0] == "layer" and e[1] == 32][0]
    assert last_extra[3] is None  # it follows a mixer
    assert last_extra[4] == 32 and l32[3] == ("normed", 31, 63)


def test_anchor_and_previous_pass_output_feed_the_adapter(monkeypatch):
    log, final, _ = run(monkeypatch, 2)
    # the stream is 0 at the start and +1 per layer: anchor = after layer 15 = 16, s_0 = after layer 31 = 32
    entry = [e for e in log if e[0] == "entry"][0]
    assert entry[2:] == (16.0, 32.0)
    # entry output = anchor*100 + 1 = 1601; each extra layer adds 1000 (mixer) + 1; every mixer reads s_0 = 32, the same for all 16
    mixers = [e for e in log if e[0] == "mixer"]
    assert len(mixers) == 16 and {e[4] for e in mixers} == {32.0} and mixers[0][3] == 1601.0
    assert [e[2] for e in mixers] == list(range(16, 32))
    assert final.item() == 1601 + 16 * 1001 + 16


def test_three_passes_pass_the_previous_pass_exit(monkeypatch):
    log, _, _ = run(monkeypatch, 3)
    entries = [e for e in log if e[0] == "entry"]
    assert len(entries) == 2 and entries[0][2] == 16.0 and entries[0][3] == 32.0
    assert entries[1][2] == 16.0 and entries[1][3] == 1601.0 + 16 * 1001  # s_prev is the first extra pass's exit
    assert [e[2] for e in log if e[0] == "layer" and e[2] >= 64] == list(range(64, 80))


def test_feature_tap_in_the_loop_comes_from_the_final_pass_only(monkeypatch):
    _, _, out = run(monkeypatch, 2, features={5, 25, 45})
    values = out["features"]
    assert set(values) == {5, 25, 45}
    assert values[5] == ("mean", 6.0)  # outside the loop: tapped once
    assert values[25] != ("mean", 26.0)  # not pass 0's visit: the final pass's, whose stream is far larger
    assert values[25][1] > 1600


def _forward_model(passes, log):
    m = model(passes, log)
    m.loop_passes = passes
    m.embed = torch.arange(6.0).reshape(6, 1).repeat(1, FLASHNEXT.hidden_size)[:, :8]  # rows of an 8-wide embedding
    m.target = dataclasses.replace(m.target, hidden_size=8)
    return m


def test_forward_returns_the_same_tail_on_both_paths(monkeypatch):
    """`forward` ends `out["norm"] = hyper` (the global mixer runs later, in `logits`) on the plain path; the looped path must return the
    same keys and the same kind of value: the stream after the last layer, [T, hc * H], nothing more."""
    monkeypatch.setattr(fm, "fk", NS(stream_mean=lambda hyper, hc, h: ("mean", hyper.item())))
    outs = {}
    for passes in (1, 2):
        log = []
        m = _forward_model(passes, log)
        ctx = NS(mode="decode", media_rows=None, positions=torch.zeros(2, dtype=torch.long), feature_request=NS(layers=set()))
        outs[passes] = (m.forward(torch.tensor([1, 2]), ctx), log)
    plain, looped = outs[1][0], outs[2][0]
    assert set(plain) == set(looped) == {"input_ids", "positions", "norm"}
    assert plain["norm"].shape == looped["norm"].shape == (2, 4 * 8)
    assert plain["norm"].dtype == looped["norm"].dtype
    assert [e[1] for e in outs[1][1] if e[0] == "layer"] == list(range(48))  # the plain path is the original loop, untouched
    assert plain["input_ids"] is not None and looped["positions"].shape == plain["positions"].shape


def test_looped_forward_refuses_per_layer_capture(monkeypatch):
    import pytest
    m = _forward_model(2, [])
    ctx = NS(mode="decode", media_rows=None, positions=torch.zeros(2, dtype=torch.long), feature_request=NS(layers=set()))
    with pytest.raises(NotImplementedError):
        m.forward(torch.tensor([1, 2]), ctx, capture=True)


def test_loop_cd_runs_before_coda_and_breaks_fusion(monkeypatch):
    for ref_mode in ("prev", "first"):
        log = []
        m = model(3, log)
        m.loop_cd_omega = 0.15
        m.loop_adapter.loop_cd_ref = ref_mode
        ctx = NS(feature_request=NS(layers=set()))
        monkeypatch.setattr(fm, "fk", NS(stream_mean=lambda hyper, hc, h: ("mean", hyper.item())))
        m._looped_forward(torch.zeros(1), None, ctx, {})
        # Last extra visit (vid 79, pass 2 L31) must NOT fuse into Coda L32, and Coda L32 must see normed=None
        last_extra = [e for e in log if e[0] == "layer" and e[2] == 79][0]
        l32 = [e for e in log if e[0] == "layer" and e[1] == 32][0]
        cd = [e for e in log if e[0] == "loop_cd"]
        assert last_extra[4] is None and l32[3] is None
        assert len(cd) == 1 and cd[0][1] == 0.15
        expected_ref = 32.0 if ref_mode == "first" else (1601.0 + 16 * 1001)
        assert cd[0][3] == expected_ref
    # Model-level loop_cd_ref (from HIBANA_LOOP_CD_REF) overrides sidecar's loop_cd_ref
    log = []
    m = model(3, log)
    m.loop_cd_omega = 0.15
    m.loop_adapter.loop_cd_ref = "prev"
    m.loop_cd_ref = "first"
    ctx = NS(feature_request=NS(layers=set()))
    monkeypatch.setattr(fm, "fk", NS(stream_mean=lambda hyper, hc, h: ("mean", hyper.item())))
    m._looped_forward(torch.zeros(1), None, ctx, {})
    cd = [e for e in log if e[0] == "loop_cd"]
    assert len(cd) == 1 and cd[0][3] == 32.0


def test_dual_depth_forward_dispatches_on_ctx_loop_passes_and_gdn_layer_count(monkeypatch):
    import pytest

    monkeypatch.setattr(fm, "fk", NS(stream_mean=lambda hyper, hc, h: ("mean", hyper.item())))
    log = []
    m = _forward_model(3, log)
    m.plans = {p: visit_plan(48, (16, 32, p)) for p in (2, 3)}
    m.available_loop_passes = (1, 2, 3)
    # Give coda view 32 a distinct tag so we verify T=1 uses clean self.layers[32] while T>1 uses visit_layers[32].
    coda32 = visit_view(m.layers[32], 32)
    coda32.mixer.layer_id = 3200
    m.visit_layers[32] = coda32

    for passes, expected_extra, expected_l32 in ((1, 0, 32), (2, 16, 3200), (3, 32, 3200)):
        log.clear()
        ctx = NS(mode="decode", media_rows=None, positions=torch.zeros(2, dtype=torch.long),
                 feature_request=NS(layers=set()), loop_passes=passes)
        m.forward(torch.tensor([1, 2]), ctx)
        layer_events = [e for e in log if e[0] == "layer"]
        assert len(layer_events) == 48 + expected_extra
        l32_vids = [e[2] for e in layer_events if e[1] == 32]
        assert l32_vids == [expected_l32]
        assert len([e for e in log if e[0] == "entry"]) == max(0, passes - 1)

    bad_ctx = NS(mode="decode", media_rows=None, positions=torch.zeros(2, dtype=torch.long),
                 feature_request=NS(layers=set()), loop_passes=4)
    with pytest.raises(ValueError, match="exceeds loaded max"):
        m.forward(torch.tensor([1, 2]), bad_ctx)

    # Active GDN layer counts per depth: 36 base + 12 per extra core pass.
    t2 = dataclasses.replace(FLASHNEXT, loop=(16, 32, 2))
    t3 = dataclasses.replace(FLASHNEXT, loop=(16, 32, 3))
    assert FLASHNEXT.gdn_layer_count(1) == 36
    assert (t2.gdn_layer_count(1), t2.gdn_layer_count(2)) == (36, 48)
    assert (t3.gdn_layer_count(1), t3.gdn_layer_count(2), t3.gdn_layer_count(3)) == (36, 48, 60)
