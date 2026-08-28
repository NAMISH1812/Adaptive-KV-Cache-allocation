"""Adaptive LRU allocator with utility scoring.

This is the novel contribution of the project. Unlike
:class:`PrefixSharingAllocator` (pure recency) or
:class:`StaticBudgetAllocator` (per-user fairness), the adaptive allocator
scores each block by a *utility* function that combines:

    1. **Recency** — when was this block last used? (LRU signal)
    2. **Frequency** — how often has it been hit? (LFU signal)
    3. **Sharing benefit** — how many other requests currently share it?
       Blocks that are widely shared are more valuable to keep because
       evicting them forces many recomputes.
    4. **Owner starvation** — has the owning user been starved of memory
       recently? If so, we preferentially evict blocks from users with
       healthy headroom.

The scoring function is::

    utility(b) = w_r * recency(b)
               + w_f * frequency(b)
               + w_s * sharing(b)
               + w_u * owner_credit(b)

Lower utility → evict first. Weights default to ``(1, 1, 2, 1)``, putting
the heaviest emphasis on the prefix-sharing benefit, which is the dominant
factor in multi-turn and multi-user workloads.

The allocator also tracks **per-user credit**: every time a user is
rejected (OOM), their credit grows; every time they successfully allocate,
it shrinks. Blocks whose owner has high credit are *protected* — utility
is boosted. This is the adaptive part: the policy self-tunes to balance
fairness against throughput.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from kv_alloc.base import BaseAllocator, KVStore, Request


@dataclass
class _BlockMeta:
    """Per-block metadata maintained only by the adaptive allocator."""

    hits: int = 0
    last_used: float = 0.0
    sharing_benefit: float = 0.0  # updated on every release/acquire
    owner: int = 0


@dataclass
class _UserCredit:
    """Tracks starvation so the utility function can self-tune."""

    successful_allocations: int = 0
    oom_count: int = 0

    @property
    def credit(self) -> float:
        # Slight saturation so credit doesn't run away.
        return self.oom_count / (1.0 + self.successful_allocations * 0.1)


class AdaptiveLRUAllocator(BaseAllocator):
    """Utility-scored adaptive eviction.

    Parameters
    ----------
    store:
        The KV block pool.
    num_users:
        Used to initialise per-user credit ledgers.
    weights:
        ``(w_recency, w_frequency, w_sharing, w_user_credit)``.
    """

    name = "adaptive_lru"

    def __init__(
        self,
        store: KVStore,
        num_users: int,
        weights: Tuple[float, float, float, float] = (1.0, 1.0, 2.0, 1.0),
    ) -> None:
        super().__init__(store)
        self.num_users = max(1, num_users)
        self.w_recency, self.w_frequency, self.w_sharing, self.w_user = weights

        self._meta: Dict[int, _BlockMeta] = {}
        self._users: Dict[int, _UserCredit] = {
            u: _UserCredit() for u in range(self.num_users)
        }
        # Recency index: insertion-ordered set of block_ids.
        self._lru: "OrderedDict[int, None]" = OrderedDict()

    # ------------------------------------------------------------------ #
    # Utility scoring                                                    #
    # ------------------------------------------------------------------ #

    def _utility(self, block_id: int, now: float) -> float:
        """Higher = keep. Lower = evict first."""
        meta = self._meta[block_id]
        # Recency: 1.0 for just-touched, decays linearly. We don't have a
        # real wall-clock reference window, so normalise by the oldest
        # block's age in the pool.
        age = max(0.0, now - meta.last_used)
        recency = 1.0 / (1.0 + age)

        frequency = meta.hits / (1.0 + meta.hits)  # asymptotic in [0,1)

        sharing = min(meta.sharing_benefit / 4.0, 1.0)

        owner_credit = self._users[meta.owner].credit / 10.0
        owner_credit = min(owner_credit, 1.0)

        return (
            self.w_recency * recency
            + self.w_frequency * frequency
            + self.w_sharing * sharing
            + self.w_user * owner_credit
        )

    def _select_victim(self, now: float) -> Optional[int]:
        """Find the lowest-utility block and evict it."""
        if not self._lru:
            return None
        victim_id = min(
            self._lru.keys(),
            key=lambda bid: self._utility(bid, now),
        )
        # Recompute utility *now* because O(n) scan is cheap at this scale.
        self._lru.pop(victim_id)
        self.store.force_evict(victim_id)
        self._meta.pop(victim_id, None)
        self.stats.evictions += 1
        return victim_id

    # ------------------------------------------------------------------ #
    # Allocation                                                         #
    # ------------------------------------------------------------------ #

    def try_allocate(self, request: Request, now: float) -> bool:
        user_id = request.user_id
        if user_id not in self._users:
            # Auto-register unknown users (e.g. late-arriving in tests).
            self._users[user_id] = _UserCredit()

        allocated: List[int] = []

        def rollback() -> None:
            for bid in allocated:
                self.store.release(bid)
                self._meta.pop(bid, None)
                self._lru.pop(bid, None)

        try:
            for key in request.block_hashes:
                existing = self.store.find_by_hash(key)
                if existing is not None:
                    self.store.acquire_existing(existing, now)
                    meta = self._meta.setdefault(existing, _BlockMeta())
                    meta.hits += 1
                    meta.last_used = now
                    meta.sharing_benefit = (
                        self.store.get(existing).refcount
                    )
                    self._lru[existing] = None
                    allocated.append(existing)
                    self.stats.prefix_hits += 1
                else:
                    while self.store.free_count == 0:
                        victim = self._select_victim(now)
                        if victim is None:
                            raise MemoryError("pool empty")
                    block = self.store.allocate_new(
                        key, request.request_id, now
                    )
                    meta = _BlockMeta(
                        hits=1,
                        last_used=now,
                        sharing_benefit=1,
                        owner=user_id,
                    )
                    self._meta[block.block_id] = meta
                    self._lru[block.block_id] = None
                    allocated.append(block.block_id)
                    self.stats.prefix_misses += 1
        except MemoryError:
            rollback()
            self._users[user_id].oom_count += 1
            self.stats.oom_events += 1
            return False

        # Success path — bump the user's allocation credit (lowers future
        # protection so the score doesn't permanently favour this user).
        self._users[user_id].successful_allocations += 1
        self._attach_blocks(request, allocated)
        return True

    # ------------------------------------------------------------------ #
    # Release                                                            #
    # ------------------------------------------------------------------ #

    def release(self, request: Request, now: float) -> None:
        block_ids = self._detach_blocks(request)
        for bid in block_ids:
            block = self.store.get(bid)
            meta = self._meta.get(bid)
            # If we still own this block (refcount > 0), refresh its
            # sharing benefit; otherwise drop the metadata entry.
            if block.refcount > 1:
                if meta is not None:
                    meta.sharing_benefit = block.refcount
                    meta.last_used = now
                # Leave it in the LRU so eviction can still target it.
            else:
                # Refcount went to zero in ``release``; nothing left to
                # track for this block.
                self._meta.pop(bid, None)
                self._lru.pop(bid, None)
            self.store.release(bid)
