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


def test_a_tool_call_token_quoted_inside_thinking_does_not_switch_the_guards_off():
    # quoted alone, and quoted as an opened-and-closed pair: both are thinking text
    for quoted in ([tg._TOOL_OPEN_ID], [tg._TOOL_OPEN_ID, 900, tg._TOOL_CLOSE_ID]):
        head = [*range(800, 820), *quoted, *range(820, 840)]
        req, change = _stream([*head, *(list(range(1000, 1030)) * 110)], prompt=[tg._OPEN_ID])  # 3,300 looping tokens
        assert change is not None and change["token"] == tg._CLOSE_ID and change["out_tokens"] < 400, (quoted, change)
        assert req._tg_v2.phase == "visible"
        req, change = _stream([*head, *range(10000, 13300)], prompt=[tg._OPEN_ID])  # no loop: the budget, 0.75 * 4096
        assert change == {"out_tokens": 3072 + 48, "token": tg._CLOSE_ID}, (quoted, change)


def test_a_tool_call_after_thinking_is_never_rewritten():
    args = list(range(1000, 1030)) * 80
    for think in ([*range(800, 805)],  # </think> and <tool_call> in one round
                  [*range(800, 840)],  # in separate rounds
                  [*range(800, 810), tg._TOOL_OPEN_ID, *range(810, 840)]):  # after a quoted <tool_call> in thinking
        ids = [*think, tg._CLOSE_ID, 760, tg._TOOL_OPEN_ID, *args, tg._TOOL_CLOSE_ID]
        req, change = _stream(ids, prompt=[tg._OPEN_ID])
        assert change is None and req.output_ids == ids, len(think)
        assert req._tg_v2.phase == "visible" and not req._tg_v2.in_tool_call


def test_think_close_reaches_the_visible_phase_after_a_quoted_tool_call():
    think = [*range(800, 840), tg._TOOL_OPEN_ID, *range(840, 900)]
    call = [tg._TOOL_OPEN_ID, *range(1000, 1030), tg._TOOL_CLOSE_ID]
    for visible in ([*range(2000, 2020)], [760, *call], [760, *call, *range(2000, 2020)]):
        ids = [*think, tg._CLOSE_ID, *visible, tg._EOS_ID]
        req, change = _stream(ids, prompt=[tg._OPEN_ID])
        assert req._tg_v2.phase == "visible", visible
        assert change is None and req.output_ids == ids, (visible, change)  # the turn's EOS is not rewritten to </think>
