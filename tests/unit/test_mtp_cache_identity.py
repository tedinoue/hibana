# SPDX-License-Identifier: Apache-2.0
"""Stored draft KV rows are restored only by a head that would have written the same rows."""
import os
from types import SimpleNamespace as NS

import torch

from hibana.cache.ssd_store import root_hash
from hibana.engine.contracts import ProposerContext
from hibana.engine.executor import Executor
from hibana.model.flashnext import mtp as head_module
from hibana.proposers.mtp import MtpProposer
from hibana.target import DEFAULT_TARGET

UPSTREAM = (DEFAULT_TARGET.model_id, DEFAULT_TARGET.model_revision, "native-mtp", "final_norm-v1", "bf16-kv-target-forced-v1")


def _identities(head):
    proposer = MtpProposer(head, ProposerContext(torch.device('cpu'), 4, 512))
    ex = Executor.__new__(Executor)
    ex.target = DEFAULT_TARGET
    ex.state_pool = NS(bytes_per_slot=DEFAULT_TARGET.state_bytes_per_slot, ssm_format=NS(kind="fp32"))
    ex.kv_pool, ex.model, ex.spec = NS(nvfp4=False), NS(), None
    bare = ex._cache_identity()
    ex.spec = NS(proposer=proposer)
    return proposer.cache_identity, ex._cache_identity(), bare


def test_stock_head_with_bf16_draft_kv_keeps_upstreams_identity():
    aux, store, bare = _identities(NS(bytes=0, kv=NS(dtype=torch.bfloat16)))
    assert aux == UPSTREAM and store == bare  # an upstream store stays valid


def test_fp8_draft_kv_is_another_store():
    aux, store, bare = _identities(NS(bytes=0, kv=NS(dtype=torch.float8_e4m3fn)))
    assert aux != UPSTREAM and aux[:len(UPSTREAM)] == UPSTREAM
    assert root_hash(store) != root_hash(bare)


def test_distilled_head_weights_are_another_store_and_so_is_each_file(tmp_path):
    body = tmp_path / "body.pt"
    body.write_bytes(b"distilled")
    first = head_module._file_identity(str(body))
    assert first == head_module._file_identity(str(body))
    os.utime(body, ns=(body.stat().st_atime_ns, body.stat().st_mtime_ns + 1))  # retrained, rewritten in place
    second = head_module._file_identity(str(body))
    assert second != first
    a = _identities(NS(bytes=0, kv=NS(dtype=torch.bfloat16), weights_identity=first))
    b = _identities(NS(bytes=0, kv=NS(dtype=torch.bfloat16), weights_identity=second))
    assert a[0] != UPSTREAM and a[0] != b[0]
    assert len({root_hash(a[1]), root_hash(b[1]), root_hash(a[2])}) == 3
