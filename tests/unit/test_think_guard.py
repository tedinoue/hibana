"""Visible-text repetition guard (recipe patch 0008, as ported): real loops stop, tool-call rounds are never rewritten.

Token-free cases from the recipe's bench/forum-followups-20261129/guard_fixture.py; the copy cases there need the
deployed tokenizer and stay in that fixture.
"""
from types import SimpleNamespace

from hibana.engine import think_guard as tg
from hibana.engine.request import Request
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


class _JsonGrammar:
    """GrammarState's contract: free until </think> when unarmed; then no stop token mid-object, only it after."""

    def __init__(self, armed):
        self.armed, self.done = armed, False

    def accept(self, token):
        if not self.armed:
            self.armed = token == tg._CLOSE_ID
            return True
        if self.done or token == tg._EOS_ID:
            return self.done and token == tg._EOS_ID
        self.done = token == 9001  # "}"
        return True


def _serve(req, ids, chunk=8):
    for start in range(0, len(ids), chunk):
        for tok in tg.apply_think_guard(req, ids[start:start + chunk], enabled_override=True):
            req.push(tok)
        if req.finished:
            break
    return req


def test_visible_rewrites_leave_a_grammar_constrained_request_alone():
    # a token the guard writes into constrained output fails the grammar, and push() ends the request as "grammar"
    params = SamplingParams(max_new_tokens=200, stop_token_ids=(tg._EOS_ID,))
    loop = list(range(1000, 1003)) * 80  # unconstrained, the guard stops this at 72 tokens with an EOS
    req = _serve(Request([1], params, grammar=_JsonGrammar(armed=True)), loop)
    assert (req.finish_reason, req.output_ids) == ("length", loop[:200])
    # EOS right after a forced </think>: the unconstrained rescue writes "\n\n" over it, here after a complete object
    params = SamplingParams(max_new_tokens=4096, stop_token_ids=(tg._EOS_ID,))
    req = _serve(Request([1, tg._OPEN_ID], params, grammar=_JsonGrammar(armed=False)), [*range(1000, 1071), tg._EOS_ID, 9000, 9001, tg._EOS_ID])
    assert (req.finish_reason, req.output_ids[71:]) == ("stop", [tg._CLOSE_ID, 9000, 9001, tg._EOS_ID])


def test_post_close_eos_rescues_empty_or_whitespace_only_and_never_hijacks_short_answers():
    tg.reset_tokenizer()
    # Empty or whitespace-only EOS right after forced </think> is rescued once with "\n\n".
    for tail in ([tg._EOS_ID], [271, tg._EOS_ID], [220, 198, tg._EOS_ID]):
        params = SamplingParams(max_new_tokens=4096, stop_token_ids=(tg._EOS_ID,))
        req = Request([1, tg._OPEN_ID], params)
        _serve(req, [*range(1000, 1071), tg._EOS_ID], chunk=8)  # premature EOS -> forced </think>
        revised = tg.apply_think_guard(req, list(tail), enabled_override=True)
        assert revised[-1] == tg._NL2_ID and req._tg_v2.rescued_post_close, (tail, revised)

    # Valid short visible answers (single letter or "#### 123") stop cleanly on EOS without double-answer injection.
    for short_ans in (
        [271, 34, tg._EOS_ID],                # "\n\nC" + EOS
        [40, tg._EOS_ID],                     # "I" + EOS
        [271, 794, 220, 16, 17, 18, tg._EOS_ID],  # "\n\n#### 123" + EOS
    ):
        params = SamplingParams(max_new_tokens=4096, stop_token_ids=(tg._EOS_ID,))
        req = Request([1, tg._OPEN_ID], params)
        _serve(req, [*range(1000, 1071), tg._EOS_ID], chunk=8)
        # Emit answer and EOS in one round or across two rounds: neither may rewrite EOS.
        revised = tg.apply_think_guard(req, list(short_ans), enabled_override=True)
        assert revised == short_ans and req._tg_v2.stopped and not req._tg_v2.rescued_post_close, (short_ans, revised)

        req2 = Request([1, tg._OPEN_ID], params)
        _serve(req2, [*range(1000, 1071), tg._EOS_ID], chunk=8)
        r_body = tg.apply_think_guard(req2, list(short_ans[:-1]), enabled_override=True)
        r_eos = tg.apply_think_guard(req2, [tg._EOS_ID], enabled_override=True)
        assert r_body == short_ans[:-1] and r_eos == [tg._EOS_ID] and not req2._tg_v2.rescued_post_close


def test_unfenced_code_and_numeric_literals_do_not_trigger_false_rep_stops():
    tg.reset_tokenizer()
    # Powers-of-ten numeric tuple inside <think> and inside unfenced Python ("def ...") must not trip repetition guard.
    pow10_body = []
    for k in range(1, 15):
        pow10_body.extend([220, 16] + [15] * k + [11])  # " 10...0," up to 10^14
    # In <think>: numeric literals pass cleanly without premature forced </think>.
    req_t, change_t = _stream([*range(2000, 2060), *pow10_body, *range(2060, 2100)], prompt=[tg._OPEN_ID])
    assert change_t is None and req_t._tg_v2.phase == "think", change_t

    # In visible output without ``` fences: line-start "def" enters unfenced code mode and preserves pow10.
    unfenced = [271, 727, 2001, 25, 198, *pow10_body, 198, 2002, tg._EOS_ID]
    req_v, change_v = _stream(unfenced)
    assert change_v is None and req_v._tg_v2.in_unfenced_code, change_v


def test_regex_alternations_inside_think_do_not_trigger_long_lownov():
    tg.reset_tokenizer()
    # Repeating 24-token regex alternation branches inside <think> must not trip long_lownov at k=4.
    regex_branch = [
        32191, 47, 2050, 29762, 15, 12, 24, 7334, 8, 2051, 58, 2205,
        6391, 30, 3164, 30, 47, 2052, 29762, 15, 12, 24, 7334, 8,
    ]  # 24 tokens, >50% syntax/digit tokens
    stream = [*range(3000, 3040)]
    for b in range(5):
        stream.extend(regex_branch)
        stream.extend([91, 3100 + b])  # "|" separator + distinct branch token
    req, change = _stream(stream, prompt=[tg._OPEN_ID])
    assert change is None and req._tg_v2.phase == "think", change
