"""Visible-text repetition guard (recipe patch 0008, as ported): real loops stop, tool-call rounds are never rewritten.

Token-free cases from the recipe's bench/forum-followups-20261129/guard_fixture.py; the copy cases there need the
deployed tokenizer and stay in that fixture.
"""
from types import SimpleNamespace

from hibana.engine import think_guard as tg
from hibana.engine.sampler import SamplingParams


def _stream(ids, initial=(), chunk=8, prompt=(), params=None):
    params = params or SimpleNamespace(max_new_tokens=4096, stop_token_ids=(tg._EOS_ID,), ignore_eos=False)
    req = SimpleNamespace(prompt_ids=list(prompt), output_ids=list(initial), params=params)
    for start in range(0, len(ids), chunk):
        emitted = ids[start:start + chunk]
        revised = tg.apply_think_guard(req, emitted, enabled_override=True)
        req.output_ids.extend(revised)
        if revised != emitted:
            return req, {"out_tokens": len(req.output_ids), "token": revised[-1]}
    return req, None


def test_visible_defaults_are_the_v1_3_values():
    assert (tg._LONG_VIS_N, tg._LONG_VIS_K, tg._LONG_VIS_HARD_K, tg._LONG_VIS_NOV_MAX) == (64, 8, 12, 0.30)
    assert (tg._SHORT_VIS_WIN, tg._SHORT_VIS_K) == (256, 7)


def test_real_loops_still_stop():
    for period, at in ((3, 72), (30, 192)):
        _, change = _stream(list(range(1000, 1000 + period)) * 80)
        assert change == {"out_tokens": at, "token": tg._EOS_ID}, (period, change)


def test_tool_call_rounds_are_never_rewritten():
    args = list(range(1000, 1030)) * 80
    for initial, rest in (((tg._TOOL_OPEN_ID,), [*args, tg._TOOL_CLOSE_ID]),
                          ((), [760, tg._TOOL_OPEN_ID, *args, tg._TOOL_CLOSE_ID])):
        req, change = _stream(rest, initial)
        assert change is None and req.output_ids == [*initial, *rest]


def test_latching_exact_acceptance_leaves_the_callers_params_alone():
    # one SamplingParams can serve several requests (n choices); the latch is this request's alone
    params = SamplingParams(max_new_tokens=4096, temperature=1.0, accept_soft=0.5, stop_token_ids=(tg._EOS_ID,))
    req, change = _stream([*range(1000, 1071), tg._EOS_ID], prompt=[tg._OPEN_ID], params=params)
    assert change == {"out_tokens": 72, "token": tg._CLOSE_ID}  # premature EOS inside <think>: rescued, exact from here
    assert req.params.accept_soft == 0.0 and params.accept_soft == 0.5
    assert req.params == SamplingParams(max_new_tokens=4096, temperature=1.0, stop_token_ids=(tg._EOS_ID,))
