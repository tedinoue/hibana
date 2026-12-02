"""The looped Flash-Next visit schedule (`loop_plan.visit_plan`): the order in which a token visits layers, and which visits start
with an adapter edit. CPU only."""

import pytest

from hibana.model.flashnext.loop_plan import Step, visit_plan

N, LOOP = 48, (16, 32)


def plan(passes):
    return visit_plan(N, (LOOP[0], LOOP[1], passes))


def test_no_loop_is_the_plain_layer_order():
    assert plan(1) == [Step("layer", i, i, 0, False) for i in range(N)]
    assert visit_plan(N, (0, 0, 1)) == plan(1)


def test_two_passes_order():
    steps = plan(2)
    assert len(steps) == 48 + 1 + 16
    kinds = [s.kind for s in steps]
    assert kinds.count("entry") == 1 and kinds.index("entry") == 32  # after pass 0's L31, before pass 1's L16
    assert [s.index for s in steps[:32]] == list(range(32)) and all(s.p == 0 and not s.mix for s in steps[:32])
    assert steps[32] == Step("entry", -1, -1, 1, False)
    extra = steps[33:49]
    assert [s.index for s in extra] == list(range(16, 32))
    assert [s.vid for s in extra] == list(range(48, 64))
    assert all(s.p == 1 and s.mix for s in extra)
    assert [s.index for s in steps[49:]] == list(range(32, 48)) and all(s.vid == s.index and s.p == 0 and not s.mix for s in steps[49:])


def test_three_passes_use_the_documented_visit_ids():
    steps = plan(3)
    extra = [s for s in steps if s.kind == "layer" and s.p > 0]
    assert len(extra) == 32
    for s in extra:
        assert s.vid == 48 + (s.index - 16) + 16 * (s.p - 1)
    assert [s.kind for s in steps].count("entry") == 2


def test_every_real_layer_runs_in_pass_zero_exactly_once_and_visit_ids_are_unique():
    for passes in (1, 2, 3):
        steps = [s for s in plan(passes) if s.kind == "layer"]
        assert sorted(s.vid for s in steps) == list(range(N + 16 * (passes - 1)))
        assert sorted(s.index for s in steps if s.p == 0) == list(range(N))


def test_bad_loops_are_refused():
    with pytest.raises(ValueError):
        visit_plan(N, (16, 32, 0))
    with pytest.raises(ValueError):
        visit_plan(N, (20, 10, 2))


def test_visit_view_shares_weights_but_not_ids():
    from types import SimpleNamespace as NS

    from hibana.model.flashnext.loop_plan import visit_view
    weight = object()
    gdn = NS(layer_id=17, w=weight)
    experts = object()
    layer = NS(index=17, mixer=gdn, moe=NS(experts=experts), attn_hc=object())
    view = visit_view(layer, 49)
    assert view is not layer and view.mixer is not gdn
    assert (view.mixer.layer_id, layer.mixer.layer_id) == (49, 17)  # the original is untouched
    assert view.mixer.w is weight and view.attn_hc is layer.attn_hc and view.index == 17
    assert view.moe is not layer.moe and view.moe.experts is experts  # its own moe object (it carries a `lora`), the same weights
    indexer = NS(name="qsa.19", qk=object())
    attn = NS(layer_id=19, indexer=indexer)
    view = visit_view(NS(index=19, mixer=attn, moe=NS()), 51)
    assert view.mixer.indexer is not indexer and view.mixer.indexer.name == "qsa.51" and indexer.name == "qsa.19"
    assert view.mixer.indexer.qk is indexer.qk and view.mixer.layer_id == 51
