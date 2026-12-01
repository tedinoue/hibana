"""Host-side paths of the speculative driver under the fork's arithmetic group (review 2026-12-01)."""
import torch

from hibana import fork
from hibana.engine import spec as spec_mod


def test_tolist_of_a_cpu_tensor_needs_no_pinned_memory(monkeypatch):
    # torch.empty(pin_memory=True) raises on a host with no CUDA; a CPU tensor has nothing to download
    monkeypatch.setattr(fork, "arith", lambda: True)
    monkeypatch.setattr(spec_mod, "_pinned_tolist", lambda t: (_ for _ in ()).throw(AssertionError("pinned path on a CPU tensor")))
    assert spec_mod._tolist(torch.tensor([[1, 2], [3, 4]])) == [[1, 2], [3, 4]]
