"""think_close: the </think> mask's line state (backtick and double-quote parity) resets at every newline, and its
tables cover the model's whole vocabulary. Both were wrong as carried from recipe 0006 (found by an outside review,
2026-12-01): only a token holding a quote AND a newline reset the line, so one odd quote in thinking masked </think>
for the lines after it, and ids past the tokenizer's last entry indexed past the tables."""
import types

import torch

from hibana.engine import think_close as tc

VOCAB = {"5": 0, '"': 1, "Ġscreen": 2, "Ċ": 3, "`": 4, "Ġplain": 5, "ĊĊ": 6, '"Ċ': 7, "```": 8, 'Ċ"': 9, "Ġ```": 10, "python": 11, "Ċ```": 12}
V = 300  # the model's vocabulary is wider than the tokenizer's (Flash-Next: 248,320 against 248,077)
NL, QUOTE, TICK, PLAIN = VOCAB["Ċ"], VOCAB['"'], VOCAB["`"], VOCAB["Ġplain"]


class _Tok:
    def __init__(self):
        self._tok = types.SimpleNamespace(get_vocab=lambda with_added_tokens=True: dict(VOCAB))

    def decode(self, ids, skip_special_tokens=True):
        return ""


def _ex():
    ex = types.SimpleNamespace(device=torch.device("cpu"), target=types.SimpleNamespace(vocab_size=V))
    tc.install(ex, _Tok())
    return ex


def _req(tokens):
    r = types.SimpleNamespace(prompt_ids=[tc.OPEN_ID], output_ids=[])
    for t in tokens:
        r.output_ids.append(t)
        tc.note(r, t)
    return r


def _logits(rows):
    return torch.zeros(rows, max(tc.CLOSE_ID, *tc.EOS_IDS) + 1)


def _close_legal_after(ex, tokens):
    r = _req(tokens)
    z = _logits(1)
    assert tc.sample(z, [r], [tokens[-1]], ex._think_nl, fence_par_flags=[tc.fence_par(r)])
    return bool(torch.isfinite(z[0, tc.CLOSE_ID]))


def test_an_odd_quote_does_not_outlive_its_line():
    ex = _ex()
    assert _close_legal_after(ex, [0, QUOTE, 2, NL])                    # 5" screen\n
    assert _close_legal_after(ex, [0, QUOTE, 2, NL, PLAIN, NL, PLAIN, VOCAB["ĊĊ"]])
    assert _close_legal_after(ex, [0, TICK, 2, NL])                     # a stray backtick
    assert _close_legal_after(ex, [0, VOCAB['"Ċ']])                     # the quote and the newline in one token
    assert tc.line_state(_req([0, QUOTE, 2, NL])) == (0, 0)
    assert tc.line_state(_req([0, NL, VOCAB['Ċ"']])) == (0, 1)          # a quote after the newline opens the new line


def test_close_stays_masked_where_it_always_was():
    ex = _ex()
    assert not _close_legal_after(ex, [0, QUOTE, 2])                    # mid-line
    assert not _close_legal_after(ex, [0, PLAIN])
    assert not _close_legal_after(ex, [VOCAB["```"], NL])               # inside an open code fence
    assert _close_legal_after(ex, [VOCAB["```"], NL, VOCAB["```"], NL])


def test_verify_resets_the_line_inside_a_draft_block():
    ex = _ex()
    r = _req([0])
    drafts = torch.tensor([[QUOTE, 2, NL, PLAIN]])                      # " screen \n plain, proposed in one round
    prev = torch.tensor([0, QUOTE, 2, NL, PLAIN])                       # the token each of the 5 rows follows
    z = _logits(5)
    assert tc.verify(z, [r], drafts, prev, ex._think_nl, fence=ex._think_fence, bt=ex._think_bt, dq=ex._think_dq)
    finite = torch.isfinite(z[:, tc.CLOSE_ID]).tolist()
    assert finite == [False, False, False, True, False], finite         # legal only on the row that follows the newline
    r2 = _req([0, QUOTE, 2, NL])                                        # the odd quote was committed a line ago
    z = _logits(2)
    assert tc.verify(z, [r2], torch.tensor([[PLAIN]]), torch.tensor([NL, PLAIN]), ex._think_nl,
                     fence=ex._think_fence, bt=ex._think_bt, dq=ex._think_dq)
    assert torch.isfinite(z[:, tc.CLOSE_ID]).tolist() == [True, False]


def test_tables_cover_the_models_vocabulary():
    ex = _ex()
    assert len(ex._think_nl) == V and len(ex._think_bt) == V and len(tc._BT_HOST) == V
    r = _req([0, V - 1])                                                # an id past the tokenizer's last entry
    z = _logits(1)
    assert tc.sample(z, [r], [V - 1], ex._think_nl, fence_par_flags=[0])
    z = _logits(2)
    assert tc.verify(z, [r], torch.tensor([[V - 1]]), torch.tensor([V - 1, V - 1]), ex._think_nl,
                     fence=ex._think_fence, bt=ex._think_bt, dq=ex._think_dq)


def test_uninstall_clears_what_install_left_for_the_next_engine():
    # A second engine in the same process for which install() does not run (fork off, or a non-Qwen tokenizer) must not
    # inherit the first one's parser switch and tables (outside review, 2026-12-01).
    _ex()
    assert tc.ACTIVE and tc._FENCE_HOST and tc._BT_HOST and tc._DQ_HOST
    tc.uninstall()
    assert tc.ACTIVE is False
    assert (tc._FENCE_HOST, tc._BT_HOST, tc._DQ_HOST) == ([], [], [])
    r = _req([VOCAB["```"], QUOTE, TICK, 250])                          # note() with no tables: no state, no error
    assert tc.fence_par(r) == 0 and tc.line_state(r) == (0, 0)
    tc.uninstall()                                                      # safe when nothing is installed
    from hibana.api import server
    assert server._think_marks(None, [tc.CLOSE_ID]) is None             # the text parser is back in charge


def test_inline_prose_triple_backticks_do_not_mask_close():
    ex = _ex()
    # "plain ```python plain\n" inside <think> is an inline prose quote, not a fenced code block.
    inline = [PLAIN, VOCAB["Ġ```"], VOCAB["python"], PLAIN, NL]
    r = _req(inline)
    assert tc.fence_par(r) == 0
    assert _close_legal_after(ex, inline)
    # Same inline prose quote inside a speculative verify draft block must not flip parity.
    r0 = _req([PLAIN])
    drafts = torch.tensor([[VOCAB["Ġ```"], VOCAB["python"], PLAIN, NL]])
    prev = torch.tensor([PLAIN, VOCAB["Ġ```"], VOCAB["python"], PLAIN, NL])
    z = _logits(5)
    assert tc.verify(z, [r0], drafts, prev, ex._think_nl, fence=ex._think_fence, bt=ex._think_bt, dq=ex._think_dq)
    assert bool(torch.isfinite(z[4, tc.CLOSE_ID]))
    # A real line-start fence after newline (and an embedded "\n```" token) still masks until closed.
    assert not _close_legal_after(ex, [PLAIN, NL, VOCAB["```"], VOCAB["python"], NL])
    assert _close_legal_after(ex, [PLAIN, NL, VOCAB["```"], VOCAB["python"], NL, VOCAB["```"], NL])
    assert not _close_legal_after(ex, [PLAIN, VOCAB["Ċ```"], NL])
    assert _close_legal_after(ex, [PLAIN, VOCAB["Ċ```"], NL, VOCAB["```"], NL])
    # An unclosed line-start fence expires after FENCE_VETO_MAX tokens so </think> is never permanently trapped.
    r_stuck = _req([PLAIN, NL, VOCAB["```"], NL] + [PLAIN] * (tc.FENCE_VETO_MAX + 1) + [NL])
    assert tc.fence_par(r_stuck) == 0
    z = _logits(1)
    assert tc.sample(z, [r_stuck], [NL], ex._think_nl, fence_par_flags=[tc.fence_par(r_stuck)])
    assert bool(torch.isfinite(z[0, tc.CLOSE_ID]))
    tc.uninstall()
