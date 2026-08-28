"""Unified static pool with no eviction.

Baseline strategy used by the report to anchor the latency/throughput
upper bound. The whole KV cache is one shared pool with no per-user
partitioning and no eviction policy — once the pool fills, every new
request is rejected.
"""

from __future__ import annotations

from typing import Optional

from kv_alloc.base import BaseAllocator, Block, KVStore, Request


class UnifiedStaticAllocator(BaseAllocator):
    """Treat the GPU KV cache as one big shared pool, no eviction.

    Allocation is straightforward: for each block-hash the request needs,
    either reuse an existing block (refcount++) or pop a free block. When
    the pool runs out of free blocks we record an OOM and reject the
    request — that's it, no eviction.
    """

    name = "unified_static"

    def __init__(self, store: KVStore) -> None:
        super().__init__(store)

    def try_allocate(self, request: Request, now: float) -> bool:
        allocated: list[int] = []
        try:
            for key in request.block_hashes:
                existing = self.store.find_by_hash(key)
                if existing is not None:
                    self.store.acquire_existing(existing, now)
                    allocated.append(existing)
                    self.stats.prefix_hits += 1
                else:
                    block = self.store.allocate_new(key, request.request_id, now)
                    allocated.append(block.block_id)
                    self.stats.prefix_misses += 1
        except MemoryError:
            # Roll back any partial allocation.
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
