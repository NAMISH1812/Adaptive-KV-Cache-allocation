"""vLLM-style hash-prefix sharing allocator.

This is the closest analogue to vLLM's default behaviour: identical
prefixes across requests share physical blocks via content-hash matching.
When the pool fills we evict in least-recently-used order — vLLM's
production policy is recency-based on block usage.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Optional

from kv_alloc.base import BaseAllocator, KVStore, Request


class PrefixSharingAllocator(BaseAllocator):
    """Content-hash prefix sharing + global LRU eviction.

    Identical-prefix detection works the same way as in
    :class:`UnifiedStaticAllocator`, but the moment we run out of free
    blocks we evict the least-recently-used block — regardless of which
    user owns it. If the evicted block is still referenced by another
    request, the next access from that request will simply re-materialise
    it (counted as a forced recompute).
    """

    name = "prefix_sharing"

    def __init__(self, store: KVStore) -> None:
        super().__init__(store)
        # OrderedDict preserves insertion order; we re-insert on every
        # access to keep ``popitem(last=False)`` returning the LRU entry.
        self._lru: "OrderedDict[int, None]" = OrderedDict()

    def _touch(self, block_id: int) -> None:
        # Insert if absent, then promote to MRU end.
        self._lru[block_id] = None
        self._lru.move_to_end(block_id, last=True)

    def _evict_one(self) -> Optional[int]:
        if not self._lru:
            return None
        block_id, _ = self._lru.popitem(last=False)  # LRU end
        self.store.force_evict(block_id)
        self.stats.evictions += 1
        if self.store.get(block_id).refcount == 0:
            # No future request was using it; nothing to recompute.
            pass
        return block_id

    def try_allocate(self, request: Request, now: float) -> bool:
        allocated: list[int] = []
        try:
            for key in request.block_hashes:
                existing = self.store.find_by_hash(key)
                if existing is not None:
                    self.store.acquire_existing(existing, now)
                    allocated.append(existing)
                    self._touch(existing)
                    self.stats.prefix_hits += 1
                else:
                    # Need a fresh block. Free one if necessary.
                    while self.store.free_count == 0:
                        evicted = self._evict_one()
                        if evicted is None:
                            raise MemoryError("pool empty, nothing to evict")
                    block = self.store.allocate_new(
                        key, request.request_id, now
                    )
                    self._touch(block.block_id)
                    allocated.append(block.block_id)
                    self.stats.prefix_misses += 1
        except MemoryError:
            for bid in allocated:
                self.store.release(bid)
            self.stats.oom_events += 1
            return False

        self._attach_blocks(request, allocated)
        return True

    def release(self, request: Request, now: float) -> None:
        block_ids = self._detach_blocks(request)
        for bid in block_ids:
            self.store.release(bid)
            # Leave LRU entry intact — the block might still be referenced
            # by other requests, and we want to track its true recency.
