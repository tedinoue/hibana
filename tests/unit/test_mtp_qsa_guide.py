# SPDX-License-Identifier: Apache-2.0
"""Guided drafting's bookkeeping: a request's guide is only ever the target's selection for that request."""
from types import SimpleNamespace

import torch

from hibana.engine.contracts import ProposerContext
from hibana.model.flashnext import attention
from hibana.proposers.mtp import MtpProposer, MtpState


class _Head:
    hidden_width = 2
    bytes = 0
    kv = SimpleNamespace(padding_pages=torch.arange(1000, 1064, dtype=torch.int32))

    def write_kv(self, *args):
        pass


def _round(proposer, b=2, s=3):
    """One device feedback pass and its publish for b requests that each accept one token."""
    requests = [SimpleNamespace(proposer_state=MtpState(draft_pos=7, pending_token=5, pending_hidden=torch.zeros((1, 2), dtype=torch.bfloat16)),
                                committed_len=7, context_len=7, finished=False, pages=torch.arange(40, 552).int()) for _ in range(b)]
    starts, _ = proposer.accepted_prepare(requests)
    proposer.feedback_device(None, torch.tensor(starts), torch.zeros(b, dtype=torch.int64), torch.ones(b, dtype=torch.int64), s,
                             norm=torch.zeros(b * s, 2, dtype=torch.bfloat16), tokens=torch.zeros(b * s, dtype=torch.int64),
                             pages=torch.arange(b * s, dtype=torch.int32))
    for r in requests:
        r.committed_len += 1
    proposer.accepted_publish(requests, [[9]] * b)
    return requests


def _proposer():
    proposer = MtpProposer(_Head(), ProposerContext(torch.device('cpu'), 4, 512), k=2)
    proposer.qsa_guide, proposer.qsa_guide_min_context, proposer.qsa_guide_width = True, 0, 4
    return proposer


def test_no_guide_is_published_when_the_feedback_pass_copied_none():
    proposer = _proposer()
    attention.QSA_GUIDE.clear()
    for r in _round(proposer):
        assert r.proposer_state.qsa_guide_pages is None  # not the buffer's zeros: page 0 is another request's


def test_wired_feedback_pass_publishes_each_requests_selection():
    proposer = _proposer()
    attention.QSA_GUIDE.clear()
    selected = torch.arange(6 * 8, dtype=torch.int32).view(6, 8) + 100
    attention.QSA_GUIDE[6, 3] = (selected,)
    try:
        requests = _round(proposer)
    finally:
        attention.QSA_GUIDE.clear()
    for i, r in enumerate(requests):
        assert r.proposer_state.qsa_guide_pages.tolist() == selected[i * 3, :4].tolist()


def test_unwired_bucket_does_not_publish_another_buckets_rows():
    proposer = _proposer()
    attention.QSA_GUIDE.clear()
    attention.QSA_GUIDE[6, 3] = (torch.full((6, 8), 77, dtype=torch.int32),)
    try:
        _round(proposer, b=2)
        requests = _round(proposer, b=1)  # no selection stashed for this bucket: the buffer still holds the other's
    finally:
        attention.QSA_GUIDE.clear()
    assert requests[0].proposer_state.qsa_guide_pages is None


def test_a_new_proposer_starts_with_no_stashed_selections():
    attention.QSA_GUIDE[6, 3] = (torch.zeros((6, 8), dtype=torch.int32),)  # an earlier engine's, in this process
    try:
        MtpProposer(_Head(), ProposerContext(torch.device('cpu'), 4, 512), k=2)
        assert not attention.QSA_GUIDE
    finally:
        attention.QSA_GUIDE.clear()
