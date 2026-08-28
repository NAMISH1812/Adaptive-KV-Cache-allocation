"""Per-user static budget allocator.

Equivalent to the vLLM "budget" mode: each user gets a fixed share of the
pool (here, ``num_blocks // num_users``). Within their own budget a user
gets LRU eviction; outside it, requests fail immediately. This isolates
noisy-neighbour effects at the cost of overall hit rate when one user is
under-loaded and another's queue is full.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Optional

from kv_alloc.base import BaseAllocator, KVStore, Request


class StaticBudgetAllocator(BaseAllocator):
    """Static per-user budgets with LRU eviction inside each partition.

    The pool is logically partitioned once at construction: ``num_users``
    users, each owning ``budget`` blocks. Within a user's partition we
    keep an LRU order; outside it we never go, even if other partitions
    have spare capacity. This is the policy the project report flags as
    fair but throughput-poor.
    """

    name = "static_budget"

    def __init__(self, store: KVStore, num_users: int) -> None:
        super().__init__(store)
        self.num_users = max(1, num_users)
        # Floor division — leftover blocks are unassigned (kept free).
        self.budget = store.num_blocks // self.num_users
        # LRU ordered set of block_ids per user.
        self._user_lru: Dict[int, "OrderedDict[int, None]"] = {
            u: OrderedDict() for u in range(self.num_users)
        }
        # Track which partition a block is currently assigned to.
        # A block belongs to user U if it was allocated *on behalf of* U,
        # even if the block's hash is shared with other users' prompts.
        self._block_owner: Dict[int, int] = {}

    def _user_used(self, user_id: int) -> int:
        return len(self._user_lru[user_id])

    def _evict_in_user(self, user_id: int) -> Optional[int]:
        lru = self._user_lru[user_id]
        if not lru:
            return None
        block_id, _ = lru.popitem(last=False)
        self.store.force_evict(block_id)
        self._block_owner.pop(block_id, None)
        self.stats.evictions += 1
        return block_id

    def try_allocate(self, request: Request, now: float) -> bool:
        user_id = request.user_id
        if user_id not in self._user_lru:
            # Unknown user → treat as a new partition if we have room
            # to add one. Otherwise reject.
            self.stats.oom_events += 1
            return False

        allocated: list[int] = []
        try:
            for key in request.block_hashes:
                existing = self.store.find_by_hash(key)
                # Even if the block exists, it might belong to a *different*
                # user's partition. Sharing across users breaks the budget
                # invariant, so we re-materialise instead.
                if (
                    existing is not None
                    and self._block_owner.get(existing) == user_id
                ):
                    self.store.acquire_existing(existing, now)
                    self._user_lru[user_id].move_to_end(existing, last=True)
                    allocated.append(existing)
                    self.stats.prefix_hits += 1
                else:
                    # Need a fresh block in this user's partition.
                    if self._user_used(user_id) >= self.budget:
                        # Try to evict one within this partition.
                        evicted = self._evict_in_user(user_id)
                        if evicted is None:
                            raise MemoryError("user budget exhausted")
                    block = self.store.allocate_new(
                        key, request.request_id, now
                    )
                    self._block_owner[block.block_id] = user_id
                    self._user_lru[user_id][block.block_id] = None
                    allocated.append(block.block_id)
                    self.stats.prefix_misses += 1
        except MemoryError:
            for bid in allocated:
                self.store.release(bid)
                self._user_lru[user_id].pop(bid, None)
                self._block_owner.pop(bid, None)
            self.stats.oom_events += 1
            return False

        self._attach_blocks(request, allocated)
        return True

    def release(self, request: Request, now: float) -> None:
        block_ids = self._detach_blocks(request)
        user_id = request.user_id
        for bid in block_ids:
            self.store.release(bid)
            # Block stays in this user's LRU; refcount tracks actual use.
            # We'll evict lazily next time the partition is full.
