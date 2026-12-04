import torch

from hibana.cache.radix import RadixCache
from hibana.cache.snapshot import Snapshot


def snaps(slots: dict, auxiliary: dict | None = None, spare: bool = False) -> list[Snapshot]:
    """Snapshots for `RadixCache.insert` from {position: slot} (and {position: drafter metadata})."""
    return [Snapshot(slot, pos, dict((auxiliary or {}).get(pos, {})), spare=spare) for pos, slot in slots.items()]


class FakePool:
    def __init__(self, n):
        self.num_slots = self.num_pages = n
        self._free = list(range(n - 1, 0, -1))
        self.freed = []

    def copy_slot(self, src: int, dst: int) -> None:
        pass

    @property
    def free_count(self):
        return len(self._free)

    def alloc(self, n=1):
        if n == 1 and not isinstance(n, torch.Tensor):
            pass
        out = [self._free.pop() for _ in range(n)]
        return torch.tensor(out, dtype=torch.int32)

    def alloc_slot(self):
        return self._free.pop()

    def alloc_with_ids(self, n):
        if n > self.free_count:
            raise MemoryError("pool exhausted")
        pages = self.alloc(n)
        return pages, pages.tolist()

    def free_ids(self, ids):
        self._free.extend(int(v) for v in ids)
        self.freed.extend(int(v) for v in ids)

    def free(self, x):
        if isinstance(x, torch.Tensor):
            self._free.extend(int(v) for v in x.tolist())
            self.freed.extend(int(v) for v in x.tolist())
        else:
            self._free.append(int(x))
            self.freed.append(int(x))


def make():
    kv, st = FakePool(1000), FakePool(20)
    return RadixCache(kv, st, torch.device("cpu")), kv, st


def test_insert_then_match_full_sequence():
    cache, kv, st = make()
    ids = [1, 2, 3, 4, 5, 6]
    pages = kv.alloc(6)
    slot = st.alloc_slot()
    assert cache.insert(ids, pages, snaps({6: slot})) == 0
    m = cache.match(ids + [7, 8])
    assert m.length == 6 and m.snapshot_slot == slot and m.pages.tolist() == pages.tolist()
    # a shorter prompt that ends inside the node has no snapshot to resume from
    m2 = cache.match([1, 2, 3])
    assert m2.length == 0 and m2.raw_length == 3


def test_checkpoint_boundaries_split_nodes_and_match_partial():
    cache, kv, st = make()
    ids = list(range(100, 110))
    pages = kv.alloc(10)
    s4, s10 = st.alloc_slot(), st.alloc_slot()
    cache.insert(ids, pages, snaps({4: s4, 10: s10}))
    m = cache.match(ids[:7] + [999])
    assert m.length == 4 and m.snapshot_slot == s4 and m.pages.tolist() == pages[:4].tolist()
    m = cache.match(ids + [999])
    assert m.length == 10 and m.snapshot_slot == s10


def test_second_insert_reuses_prefix_and_reports_new_start():
    cache, kv, st = make()
    a = [1, 2, 3, 4]
    pa = kv.alloc(4)
    sa = st.alloc_slot()
    cache.insert(a, pa, snaps({4: sa}))
    b = [1, 2, 3, 4, 5, 6]
    pb = kv.alloc(6)
    sb = st.alloc_slot()
    new_start = cache.insert(b, pb, snaps({6: sb}))
    assert new_start == 4
    kv.free(pb[:new_start])  # caller frees duplicated prefix pages
    m = cache.match(b + [7])
    assert m.length == 6 and m.pages.tolist() == pa.tolist() + pb[4:].tolist()
    assert cache.cached_tokens == 6


def test_divergent_branch_splits_and_evicts_lru():
    cache, kv, st = make()
    a = [1, 2, 3, 4]
    cache.insert(a, kv.alloc(4), snaps({4: st.alloc_slot()}))
    b = [1, 2, 9, 9]
    cache.insert(b, kv.alloc(4), snaps({4: st.alloc_slot()}))
    assert cache.match(a + [0]).length == 4 and cache.match(b + [0]).length == 4
    # lock branch b (in use), evict: only a's leaf can go
    mb = cache.match(b + [0])
    lock = cache.lock(mb.node, owner="test")
    kv._free = []  # pretend the pool is empty
    cache.evict(need_pages=1)
    assert cache.match(a + [0]).length == 0 and cache.match(b + [0]).length == 4
    assert cache.evictions == 1 and len(kv.freed) == 2  # a's two unique pages
    cache.unlock(lock)
    cache.flush()
    assert cache.cached_tokens == 0 and len(st._free) == 19


def test_new_snapshot_on_existing_prefix_keeps_its_matching_auxiliary():
    cache, kv, st = make()
    ids = [1, 2, 3, 4]
    cache.insert(ids, kv.alloc(4), snaps({4: st.alloc_slot()}, {4: {'draft': 'end'}}))
    slot = st.alloc_slot()
    pages = kv.alloc(4)
    duplicate = cache.insert(ids, pages, snaps({2: slot}, {2: {'draft': 'middle'}}))
    kv.free(pages[:duplicate])
    match = cache.match([1, 2, 9])
    assert match.snapshot_slot == slot and match.snapshot.auxiliary == {'draft': 'middle'}
    # Discarding a duplicate snapshot must also discard its different features.
    pages = kv.alloc(4)
    duplicate = cache.insert(ids, pages, snaps({2: st.alloc_slot()}, {2: {'draft': 'wrong'}}))
    kv.free(pages[:duplicate])
    assert cache.match([1, 2, 9]).snapshot.auxiliary == {'draft': 'middle'}
    cache.flush()
    assert st.free_count == 19 and kv.free_count == 999


def test_snapshot_pressure_preserves_kv_and_the_locked_resume_state():
    """Updated from main (lock semantics): main's lock protected every snapshot on the locked path; a lock protects
    the KV of its whole path but only the snapshot of the node it sits on (SGLang's lock_ref and its state lock), so
    the interior snapshot at 2 goes under slot pressure while the lock is there, its node's KV stays, and the locked
    snapshot at 4 stays."""
    cache, kv, st = make()
    ids = [1, 2, 3, 4]
    first, last = st.alloc_slot(), st.alloc_slot()
    cache.insert(ids, kv.alloc(4), snaps({2: first, 4: last}, {2: {'draft': 'old'}, 4: {'draft': 'new'}}))
    match = cache.match(ids)
    lock = cache.lock(match.node, owner="test")
    cache.evict(need_slots=19)
    assert first in st.freed and last not in st.freed
    assert cache.cached_tokens == 4 and cache.snapshot_evictions == 1 and cache.evictions == 0
    cache.unlock(lock)
    assert cache.match(ids).snapshot.auxiliary == {'draft': 'new'}
    cache.evict(need_slots=19)  # unlocked now: the leaf goes whole, and the dead KV above it with it
    assert last in st.freed and cache.cached_tokens == 0 and cache.pruned == 1
    assert st.free_count == 19 and kv.free_count == 999


def test_namespaces_isolate_prefixes_and_evict_under_shared_lru():
    cache, kv, st = make()
    ids = [10, 20, 30, 40]
    p1, s1 = kv.alloc(4), st.alloc_slot()
    p2, s2 = kv.alloc(4), st.alloc_slot()
    assert cache.insert(ids, p1, snaps({4: s1}), namespace=1) == 0
    assert cache.insert(ids, p2, snaps({4: s2}), namespace=2) == 0
    m1 = cache.match(ids + [99], namespace=1)
    m2 = cache.match(ids + [99], namespace=2)
    m3 = cache.match(ids + [99], namespace=3)
    assert m1.length == 4 and m1.snapshot_slot == s1 and m1.pages.tolist() == p1.tolist()
    assert m2.length == 4 and m2.snapshot_slot == s2 and m2.pages.tolist() == p2.tolist()
    assert m3.length == 0 and m3.raw_length == 0
    n1 = cache.node_at(ids, namespace=1)
    n2 = cache.node_at(ids, namespace=2)
    assert n1 is not None and n2 is not None and n1 is not n2
    assert len(n1.key) == len(n1.pages) == 4 and len(n2.key) == len(n2.pages) == 4
    assert cache.cached_tokens == 8 and cache.evictable_size() == 8 and cache.state_evictable_size() == 2
    cache.check()
    # Lock namespace 2 and force KV eviction: namespace 1 goes, namespace 2 stays protected.
    owner = object()
    lock = cache.lock(n2, owner=owner)
    assert cache.evictable_size() == 4 and cache.protected_size() == 4
    cache.check(owners=[owner])
    saved_free = kv._free
    kv._free = []
    cache.evict(need_pages=1)
    kv._free = saved_free + kv._free
    assert cache.match(ids + [99], namespace=1).length == 0
    assert cache.match(ids + [99], namespace=2).snapshot_slot == s2
    assert cache.cached_tokens == 4
    cache.check(owners=[owner])
    cache.unlock(lock)
    cache.flush()
    assert not cache.flushing and cache.cached_tokens == 0
    assert st.free_count == 19 and kv.free_count == 999
    cache.check()


def test_state_manager_can_admit_and_lifecycle_respect_namespace():
    from hibana.cache.request_state import StateManager
    from hibana.engine.request import Request
    from hibana.engine.sampler import SamplingParams

    kv, st = FakePool(17), FakePool(9)  # 16 usable KV pages, 8 usable state slots
    # StateManager.admit calls recurrent.alloc() with no args -> returns an int slot
    st.alloc = st.alloc_slot
    cache = RadixCache(kv, st, torch.device("cpu"))
    sm = StateManager(kv, st, cache)
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    prompt2 = prompt + [99]
    params = SamplingParams(max_new_tokens=2, stop_token_ids=())

    r1 = Request(prompt_ids=list(prompt), params=params, loop_passes=1)
    assert sm.can_admit(prompt, reserve=4, namespace=1)
    sm.admit(r1, prompt)
    sm.commit_prefill(r1, len(prompt))
    r1.push(42)
    sm.release(r1)  # caches prompt[:10] (snapshot at 10) in namespace=1
    sm.check()

    # Hold a lock on namespace 1 (another active T=1 request sharing the 10-token prefix):
    # 10 cached (locked) + 1 own = 11 used, 5 free, 0 evictable.
    r_hold = Request(prompt_ids=list(prompt2), params=params, loop_passes=1)
    sm.admit(r_hold, prompt2)
    assert r_hold.prefix_len == 10
    sm.check()

    # Namespace 1 shares the 10 locked pages (needs 1 + 4 = 5 <= 5); namespace 2 has no hit (needs 11 + 4 = 15 > 5).
    assert sm.can_admit(prompt2, reserve=4, namespace=1)
    assert not sm.can_admit(prompt2, reserve=4, namespace=2)
    sm.retract(r_hold)
    sm.check()

    # After r_hold releases its lock, namespace 2 can evict namespace 1 to fit, and still gets prefix_len == 0.
    assert sm.can_admit(prompt2, reserve=4, namespace=2)
    r2 = Request(prompt_ids=list(prompt2), params=params, loop_passes=2)
    sm.admit(r2, prompt2)
    assert r2.prefix_len == 0  # must not hit namespace 1
    sm.commit_prefill(r2, len(prompt2))
    r2.push(43)
    sm.release(r2)
    sm.check()

    # A second loop_passes=2 request hits namespace 2's cached prefix.
    r3 = Request(prompt_ids=prompt2 + [100], params=params, loop_passes=2)
    sm.admit(r3, r3.prompt_ids)
    assert r3.prefix_len == 11
    sm.check()
    sm.release(r3)
    sm.check()
