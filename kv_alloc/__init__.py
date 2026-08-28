"""Adaptive KV Cache Allocation — allocator package.

This package implements four strategies for managing KV-cache memory in an
LLM serving system:

  * ``UnifiedStaticAllocator``     – single shared pool, no eviction.
  * ``PrefixSharingAllocator``     – vLLM-style hash-prefix deduplication.
  * ``StaticBudgetAllocator``      – fixed per-user quotas, LRU within user.
  * ``AdaptiveLRUAllocator``      – novel: utility-scored eviction with
                                    adaptive reward for hit frequency,
                                    recency, and prefix-sharing benefit.

All allocators share the same interface defined in :class:`BaseAllocator`.
"""

from kv_alloc.base import (
    AllocatorStats,
    BaseAllocator,
    Block,
    KVStore,
    Request,
)
from kv_alloc.unified_static import UnifiedStaticAllocator
from kv_alloc.prefix_sharing import PrefixSharingAllocator
from kv_alloc.static_budget import StaticBudgetAllocator
from kv_alloc.adaptive_lru import AdaptiveLRUAllocator

__all__ = [
    "AllocatorStats",
    "BaseAllocator",
    "Block",
    "KVStore",
    "Request",
    "UnifiedStaticAllocator",
    "PrefixSharingAllocator",
    "StaticBudgetAllocator",
    "AdaptiveLRUAllocator",
]
