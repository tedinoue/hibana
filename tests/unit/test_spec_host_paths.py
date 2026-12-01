"""Host-side paths of the speculative driver under the fork's arithmetic group (review 2026-12-01)."""
import time
from types import SimpleNamespace

import torch

from hibana import fork
from hibana.cache.request_state import Reservation, StateManager
from hibana.engine import spec as spec_mod
from hibana.engine.contracts import VerifiedFeatures
from hibana.engine.request import Request
from hibana.engine.sampler import SamplingParams


def test_tolist_of_a_cpu_tensor_needs_no_pinned_memory(monkeypatch):
    # torch.empty(pin_memory=True) raises on a host with no CUDA; a CPU tensor has nothing to download
    monkeypatch.setattr(fork, "arith", lambda: True)
    monkeypatch.setattr(spec_mod, "_pinned_tolist", lambda t: (_ for _ in ()).throw(AssertionError("pinned path on a CPU tensor")))
    assert spec_mod._tolist(torch.tensor([[1, 2], [3, 4]])) == [[1, 2], [3, 4]]


def test_think_close_bias_skips_greedy_rows_of_a_mixed_batch(monkeypatch):
    # An all-greedy batch never gets the bias (it takes the argmax path), so a greedy row that shares a batch with a
    # sampled request must not get it either: its output would depend on its batch-mates.
    monkeypatch.setattr(fork, "arith", lambda: True)
    monkeypatch.setattr(spec_mod, "_think_close_bias", lambda r: 5.0)
    monkeypatch.setattr(spec_mod, "_tg_close_id", lambda: 4)
    pool = SimpleNamespace(ssm_all=torch.zeros((1, 2, 1)), conv_all=torch.zeros((1, 2, 1)), num_slots=2)
    ex = SimpleNamespace(state_pool=pool, kv_pool=SimpleNamespace(free_ids=lambda ids: None))
    ex.state = StateManager(ex.kv_pool, pool)
    spec = spec_mod.SpecDecoder.__new__(spec_mod.SpecDecoder)
    spec.ex, spec.k, spec.steps, spec.timing = ex, 2, 3, False
    spec.proposer = SimpleNamespace(accepted_batch=lambda *args: None)
    spec.inter_ssm_all = torch.zeros((1, 2, 3, 1))
    spec.conv_windows_all = spec.inter_ssm_all.clone()
    spec.replay = None
    spec.reset_stats()
    reqs = []
    for slot, temperature in enumerate((0.0, 1.0)):
        params = SamplingParams(max_new_tokens=20, temperature=temperature, top_k=1, top_p=1.0, seed=3, stop_token_ids=())
        r = Request([1], params, slot=slot, pages=torch.tensor([101 + 10 * slot]), prefill_pos=1)
        r.generator = torch.Generator().manual_seed(3)
        r.committed_len = 1
        r.push(10)
        pages = [102 + 10 * slot, 103 + 10 * slot, 104 + 10 * slot]
        r.reservation = Reservation(torch.tensor(pages), pages)
        reqs.append(r)
    logits = torch.full((2, 3, 8), -1.0)
    logits[:, 0, 5] = 1.0  # the target's first token is the draft's ...
    logits[:, 0, 4] = 0.5  # ... unless </think> (4 here) gets the +5 bias
    logits[:, 1, 6] = 1.0
    now = time.perf_counter()
    spec._accept(reqs, torch.tensor([[5, 7], [5, 7]]), logits, VerifiedFeatures(), now, now, proposal=SimpleNamespace(probabilities=None, support=None))
    assert reqs[0].output_ids == [10, 5, 6]  # greedy: what it emits alone
    assert reqs[1].output_ids == [10, 4]  # sampled (top_k=1): the bias still applies
