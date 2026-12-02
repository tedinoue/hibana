"""The looped Flash-Next trial's allocation contract: `Target.loop` adds virtual layers (visits) to the cache pools and
nothing else changes while it is off. CPU only."""

import dataclasses

import pytest
import torch

from hibana.cache.kv_pool import KvPool
from hibana.cache.state_pool import StatePool
from hibana.target import FLASHNEXT

CPU = torch.device("cpu")


def looped(passes: int = 2):
    return dataclasses.replace(FLASHNEXT, loop=(16, 32, passes))


def test_default_loop_is_off_and_ids_are_the_checkpoints():
    t = FLASHNEXT
    assert t.loop == (0, 0, 1)
    assert t.visit_types == t.layer_types
    assert t.gdn_layer_ids == [i for i, k in enumerate(t.layer_types) if k == "linear_attention"]
    assert t.attention_layer_ids == [i for i, k in enumerate(t.layer_types) if k == "full_attention"]


def test_one_pass_loop_equals_no_loop():
    assert looped(1).visit_types == FLASHNEXT.visit_types
    assert looped(1).gdn_layer_ids == FLASHNEXT.gdn_layer_ids


def test_two_passes_add_twelve_gdn_and_four_attention_visits():
    t = looped(2)
    assert len(t.visit_types) == 48 + 16
    assert t.layer_types == FLASHNEXT.layer_types and t.num_layers == 48  # the checkpoint's view is untouched
    assert t.attention_layer_ids[:12] == FLASHNEXT.attention_layer_ids  # real layers keep their ids
    assert t.gdn_layer_ids[:36] == FLASHNEXT.gdn_layer_ids
    assert t.attention_layer_ids[12:] == [48 + 3, 48 + 7, 48 + 11, 48 + 15]  # layers 19, 23, 27, 31 -> visits 51, 55, 59, 63
    assert t.gdn_layer_ids[36:] == [48 + i for i in range(16) if (16 + i + 1) % 4]  # the other twelve
    assert len(t.gdn_layer_ids[36:]) == 12


def test_three_passes_continue_the_numbering():
    t = looped(3)
    assert len(t.visit_types) == 48 + 32
    assert t.attention_layer_ids[-1] == 48 + 16 + 15


def test_visit_ids_follow_the_documented_formula():
    t = looped(3)
    for p in (1, 2):
        for layer in range(16, 32):
            v = 48 + (layer - 16) + 16 * (p - 1)
            assert t.visit_types[v] == FLASHNEXT.layer_types[layer]


def test_state_pool_gains_one_row_per_extra_gdn_visit():
    base, two = StatePool(3, CPU, target=_small(FLASHNEXT)), StatePool(3, CPU, target=_small(looped(2)))
    assert base.conv_all.shape[0] == len(FLASHNEXT.gdn_layer_ids) == 36
    assert two.conv_all.shape[0] == 48
    assert two.ssm_all.shape[0] == 48
    assert set(two.conv) == set(looped(2).gdn_layer_ids) and set(two.conv) > set(base.conv)


def test_state_bytes_per_slot_grow_by_twelve_layers():
    t = looped(2)
    assert t.state_bytes_per_slot - FLASHNEXT.state_bytes_per_slot == 12 * FLASHNEXT.state_bytes_per_layer


def test_kv_pool_gains_one_k_and_v_per_extra_attention_visit():
    base, two = KvPool(8, CPU, target=FLASHNEXT, dtype=torch.uint8), KvPool(8, CPU, target=looped(2), dtype=torch.uint8)
    assert len(base.k) == 12 and len(two.k) == 16 and len(two.v) == 16
    assert set(two.k) - set(base.k) == {51, 55, 59, 63}


def test_a_bad_loop_is_refused():
    for bad in ((16, 32, 0), (32, 16, 2), (0, 49, 2), (-1, 4, 2)):
        with pytest.raises(ValueError):
            dataclasses.replace(FLASHNEXT, loop=bad)


def _small(t):
    """A target with tiny per-layer states so a CPU pool is cheap: only the layer count matters here."""
    return dataclasses.replace(t, linear_num_key_heads=1, linear_num_value_heads=1, linear_key_head_dim=2, linear_value_head_dim=2,
                               linear_conv_kernel=2)
