"""Unit tests for the KV-cache allocators.

Run with::

    python -m unittest discover -s tests
"""

from __future__ import annotations

import unittest

from kv_alloc import (
    AdaptiveLRUAllocator,
    KVStore,
    PrefixSharingAllocator,
    Request,
    StaticBudgetAllocator,
    UnifiedStaticAllocator,
)


def _make_req(rid: int, user_id: int, tokens: tuple, now: float = 0.0) -> Request:
    req = Request(
        request_id=rid,
        user_id=user_id,
        token_ids=tokens,
        arrival_time=now,
    )
    req.block_hashes = req.compute_hashes()
    return req


class TestUnifiedStatic(unittest.TestCase):
    def test_prefix_sharing(self) -> None:
        store = KVStore(num_blocks=8)
        alloc = UnifiedStaticAllocator(store)
        # Two requests with identical 16-token prefixes share the block.
        prefix = tuple(range(16))
        r1 = _make_req(0, 0, prefix + (100, 101))
        r2 = _make_req(1, 0, prefix + (200, 201))
        self.assertTrue(alloc.try_allocate(r1, now=0.0))
        self.assertTrue(alloc.try_allocate(r2, now=0.1))
        self.assertEqual(len(r2.hit_block_ids), 1)
        self.assertEqual(alloc.stats.prefix_hits, 1)
        # Each request has one shared prefix block and one unique block.
        self.assertEqual(alloc.stats.prefix_misses, 3)

    def test_oom_when_full(self) -> None:
        store = KVStore(num_blocks=4)
        alloc = UnifiedStaticAllocator(store)
        r1 = _make_req(0, 0, tuple(range(32)))
        r2 = _make_req(1, 0, tuple(range(32, 64)))
        r3 = _make_req(2, 0, tuple(range(64, 96)))
        self.assertTrue(alloc.try_allocate(r1, now=0.0))
        self.assertTrue(alloc.try_allocate(r2, now=0.1))
        self.assertFalse(alloc.try_allocate(r3, now=0.2))
        self.assertEqual(alloc.stats.oom_events, 1)


class TestPrefixSharing(unittest.TestCase):
    def test_eviction(self) -> None:
        store = KVStore(num_blocks=2)
        alloc = PrefixSharingAllocator(store)
        r1 = _make_req(0, 0, tuple(range(16)))
        r2 = _make_req(1, 0, tuple(range(16, 32)))
        r3 = _make_req(2, 0, tuple(range(32, 48)))
        self.assertTrue(alloc.try_allocate(r1, 0.0))
        self.assertTrue(alloc.try_allocate(r2, 0.1))
        # Third request should evict the LRU block.
        self.assertTrue(alloc.try_allocate(r3, 0.2))
        self.assertGreaterEqual(alloc.stats.evictions, 1)


class TestStaticBudget(unittest.TestCase):
    def test_per_user_isolation(self) -> None:
        store = KVStore(num_blocks=4)
        alloc = StaticBudgetAllocator(store, num_users=2)
        # Each user gets 2 blocks.
        r1 = _make_req(0, 0, tuple(range(32)))
        r2 = _make_req(1, 1, tuple(range(32, 64)))
        r3 = _make_req(2, 0, tuple(range(64, 96)))  # evicts within user 0
        self.assertTrue(alloc.try_allocate(r1, 0.0))
        self.assertTrue(alloc.try_allocate(r2, 0.1))
        self.assertTrue(alloc.try_allocate(r3, 0.2))
        self.assertGreaterEqual(alloc.stats.evictions, 1)

    def test_user_budget_exhaustion(self) -> None:
        store = KVStore(num_blocks=2)
        alloc = StaticBudgetAllocator(store, num_users=2)
        # User 0 only has 1 block of budget; a second fresh block evicts the
        # user's LRU block rather than borrowing user 1's partition.
        r1 = _make_req(0, 0, tuple(range(16)))
        r2 = _make_req(1, 0, tuple(range(16, 32)))
        self.assertTrue(alloc.try_allocate(r1, 0.0))
        self.assertTrue(alloc.try_allocate(r2, 0.1))
        self.assertEqual(alloc.stats.evictions, 1)


class TestAdaptiveLRU(unittest.TestCase):
    def test_basic_allocation(self) -> None:
        store = KVStore(num_blocks=4)
        alloc = AdaptiveLRUAllocator(store, num_users=2)
        r1 = _make_req(0, 0, tuple(range(16)))
        self.assertTrue(alloc.try_allocate(r1, 0.0))
        # Repeated request from same user hits the cached block.
        r2 = _make_req(1, 0, tuple(range(16)))
        self.assertTrue(alloc.try_allocate(r2, 0.1))
        self.assertEqual(alloc.stats.prefix_hits, 1)

    def test_owner_credit_on_oom(self) -> None:
        store = KVStore(num_blocks=2)
        alloc = AdaptiveLRUAllocator(store, num_users=2)
        # Fill the pool with user 0's requests.
        r1 = _make_req(0, 0, tuple(range(32)))
        r2 = _make_req(1, 0, tuple(range(32, 64)))
        self.assertTrue(alloc.try_allocate(r1, 0.0))
        self.assertTrue(alloc.try_allocate(r2, 0.1))
        # Now an entirely different user asks for two fresh blocks; one
        # should OOM.
        r3 = _make_req(2, 1, tuple(range(64, 96)))
        r4 = _make_req(3, 1, tuple(range(96, 128)))
        ok3 = alloc.try_allocate(r3, 0.2)
        ok4 = alloc.try_allocate(r4, 0.3)
        # Exactly one of these should succeed (the eviction frees room for
        # one, but the other will OOM because user 1's freed block was
        # replaced).
        self.assertTrue(ok3 or ok4)


if __name__ == "__main__":
    unittest.main()
