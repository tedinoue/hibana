# SPDX-License-Identifier: Apache-2.0
"""The guided draft step attends each page once: the target's selection minus the recent window and the first page."""
import torch

from hibana.proposers.mtp import guided_pages


def test_overlap_with_recent_is_attended_once():
    attended = torch.arange(1, 101, dtype=torch.int32)          # pages 1..100 (page 0 never in the dense list)
    guide = torch.tensor([5, 12, 95, 99, 40], dtype=torch.int64)  # 95 and 99 also sit in the recent window
    out = guided_pages(attended, guide, 10, 0)
    assert out.dtype == attended.dtype
    assert out.tolist() == [5, 12, 40] + list(range(91, 101))
    assert len(set(out.tolist())) == out.numel()


def test_first_page_is_dropped_from_the_selection():
    attended = torch.arange(1, 51, dtype=torch.int32)
    out = guided_pages(attended, torch.tensor([0, 3, 7], dtype=torch.int32), 8, 0)
    assert 0 not in out.tolist() and out.tolist()[:2] == [3, 7]


def test_no_overlap_keeps_the_old_concatenation():
    attended = torch.arange(1, 1001, dtype=torch.int32)
    guide = torch.tensor([10, 20, 30], dtype=torch.int32)
    assert torch.equal(guided_pages(attended, guide, 100, 0), torch.cat([guide, attended[-100:]]))


def test_padding_entries_of_the_selection_are_dropped():
    attended = torch.arange(1, 1001, dtype=torch.int32)
    guide = torch.cat([torch.tensor([10, 20, 30], dtype=torch.int32), torch.full((48,), -1, dtype=torch.int32)])
    out = guided_pages(attended, guide, 100, 0)
    assert int(out.min()) >= 0  # a -1 page id would index before the draft KV pool
    assert torch.equal(out, torch.cat([guide[:3], attended[-100:]]))
