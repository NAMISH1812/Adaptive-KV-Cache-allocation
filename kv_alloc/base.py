"""Core data structures for the KV-cache allocator simulator.

The model is intentionally block-level (rather than token-level) to mirror
how vLLM, SGLang, and other production engines partition their KV cache:

    * Memory is divided into fixed-size *blocks* (a block stores the KV
      tensors for ``block_size`` tokens of a single sequence).
    * Each block is identified by a content-derived *hash*; identical
      token ranges across different requests produce identical hashes,
      which lets prefix-sharing allocators dedupe physical storage.
    * Requests arrive over time, allocate blocks for their prompt and
      (optionally) generated tokens, then release those blocks.

This file defines:

    * :class:`Block`        – one physical KV-cache block.
    * :class:`Request`      – one in-flight generation request.
    * :class:`KVStore`      – a pool of blocks with O(1) lookup.
    * :class:`BaseAllocator`– abstract strategy interface.
    * :class:`AllocatorStats` – per-run metric tally.
"""

from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterable, List, Optional, Set, Tuple

BLOCK_SIZE = 16  # tokens per block (matches vLLM default)


def hash_block(tokens: Tuple[int, ...]) -> str:
    """Stable hash of a token-range tuple.

    Uses SHA-1 (truncated to 16 hex chars) so that an identical prefix
    across two requests produces an identical block hash. SHA-1 collisions
    over 16-token int sequences are negligible for a simulator.
    """
    h = hashlib.sha1()
    # Pack as little-endian 64-bit ints; deterministic across runs.
    h.update(len(tokens).to_bytes(8, "little"))
    for t in tokens:
        h.update(int(t).to_bytes(8, "little"))
    return h.hexdigest()[:16]


@dataclass
class Block:
    """One physical KV-cache block.

    ``key`` is the content hash of the token range; two requests whose
    prompts share a prefix will produce blocks with identical keys and can
    therefore share physical storage (refcount > 1).
    """

    block_id: int
    key: str
    refcount: int = 0
    last_used: float = 0.0  # wall-clock time of most recent access
    owner: Optional[int] = None  # request_id that first allocated it
    created_at: float = 0.0

    def is_shared(self) -> bool:
        return self.refcount > 1


@dataclass
class Request:
    """One generation request.

    ``token_ids`` is the *full* token sequence of the request — the prompt
    plus any already-generated output. The allocator only sees hashes for
    block-sized chunks, never the raw tokens. ``prompt_len`` is the number
    of leading tokens that are "prompt" (not generated output) — used by
    the simulator to know when decoding is finished.
    """

    request_id: int
    user_id: int
    token_ids: Tuple[int, ...]
    arrival_time: float
    prompt_len: int = 0
    output_len: int = 0
    block_hashes: List[str] = field(default_factory=list)
    allocated_block_ids: List[int] = field(default_factory=list)
    hit_block_ids: List[int] = field(default_factory=list)
    finished: bool = False
    finish_time: Optional[float] = None

    @property
    def num_blocks(self) -> int:
        return (len(self.token_ids) + BLOCK_SIZE - 1) // BLOCK_SIZE

    def compute_hashes(self) -> List[str]:
        """Compute the content hashes for every block in this request."""
        hashes: List[str] = []
        for start in range(0, len(self.token_ids), BLOCK_SIZE):
            chunk = tuple(self.token_ids[start : start + BLOCK_SIZE])
            hashes.append(hash_block(chunk))
        return hashes


class KVStore:
    """Pool of physical blocks with O(1) hash and id lookups.

    The store does not implement an eviction policy — it only owns the
    blocks. Each :class:`BaseAllocator` is free to call ``evict(block_id)``
    to free any block, including a shared one (which decrements refcount
    rather than destroying the data).
    """

    def __init__(self, num_blocks: int) -> None:
        self.num_blocks = num_blocks
        self._blocks: List[Block] = [
            Block(block_id=i, key="") for i in range(num_blocks)
        ]
        self._free: Deque[int] = deque(range(num_blocks))
        self._by_hash: Dict[str, int] = {}

    # ------------------------------------------------------------------ #
    # Accessors                                                          #
    # ------------------------------------------------------------------ #

    @property
    def free_count(self) -> int:
        return len(self._free)

    @property
    def used_count(self) -> int:
        return self.num_blocks - len(self._free)

    def get(self, block_id: int) -> Block:
        return self._blocks[block_id]

    def find_by_hash(self, key: str) -> Optional[int]:
        return self._by_hash.get(key)

    def all_blocks(self) -> Iterable[Block]:
        return iter(self._blocks)

    # ------------------------------------------------------------------ #
    # Mutators                                                           #
    # ------------------------------------------------------------------ #

    def allocate_new(self, key: str, owner: int, now: float) -> Block:
        """Pop a free block, initialise it, and index it by hash.

        Raises ``MemoryError`` if the pool is exhausted.
        """
        if not self._free:
            raise MemoryError("KV cache exhausted")
        block_id = self._free.popleft()
        block = self._blocks[block_id]
        block.key = key
        block.refcount = 1
        block.last_used = now
        block.owner = owner
        block.created_at = now
        self._by_hash[key] = block_id
        return block

    def acquire_existing(self, block_id: int, now: float) -> Block:
        """Bump refcount on an existing block (prefix-share path)."""
        block = self._blocks[block_id]
        block.refcount += 1
        block.last_used = now
        return block

    def release(self, block_id: int) -> None:
        """Decrement refcount; free the slot when it reaches zero."""
        block = self._blocks[block_id]
        block.refcount -= 1
        if block.refcount <= 0:
            self._by_hash.pop(block.key, None)
            block.key = ""
            block.owner = None
            self._free.append(block_id)

    def force_evict(self, block_id: int) -> None:
        """Drop refcount to zero and free the slot, ignoring current refs.

        Allocators that choose to evict a still-referenced block do so at
        their own risk — any request still pointing at ``block_id`` will
        have to re-materialise it (recompute) on next access.
        """
        block = self._blocks[block_id]
        block.refcount = 0
        self._by_hash.pop(block.key, None)
        block.key = ""
        block.owner = None
        self._free.append(block_id)


# ---------------------------------------------------------------------- #
# Allocator interface                                                    #
# ---------------------------------------------------------------------- #


@dataclass
class AllocatorStats:
    """Tally of one allocator's behaviour over a run.

    The simulator aggregates one of these per allocator. Plots and the
    final report consume these fields directly.
    """

    name: str
    total_requests: int = 0
    completed_requests: int = 0
    oom_events: int = 0

    # Cache effectiveness
    prefix_hits: int = 0
    prefix_misses: int = 0
    evictions: int = 0
    forced_recomputes: int = 0

    # Latency (seconds)
    ttft_sum: float = 0.0
    ttft_count: int = 0
    ttft_samples: List[float] = field(default_factory=list)

    # Throughput
    completed_tokens: int = 0

    # Fairness: per-user completed-request count, captured at end of run
    per_user_completed: Dict[int, int] = field(default_factory=dict)

    # End-of-run utilisation (snapshot)
    final_utilization: float = 0.0

    def record_ttft(self, value: float) -> None:
        self.ttft_sum += value
        self.ttft_count += 1
        self.ttft_samples.append(value)

    @property
    def mean_ttft(self) -> float:
        return self.ttft_sum / self.ttft_count if self.ttft_count else 0.0

    @property
    def p99_ttft(self) -> float:
        if not self.ttft_samples:
            return 0.0
        s = sorted(self.ttft_samples)
        idx = max(0, int(0.99 * (len(s) - 1)))
        return s[idx]

    @property
    def hit_rate(self) -> float:
        total = self.prefix_hits + self.prefix_misses
        return self.prefix_hits / total if total else 0.0

    def throughput_tokens_per_sec(self, sim_duration: float) -> float:
        return self.completed_tokens / sim_duration if sim_duration > 0 else 0.0


class BaseAllocator(ABC):
    """Abstract base class for KV-cache allocation strategies.

    Subclasses implement :meth:`try_allocate` and :meth:`release`. The
    simulator drives them through the lifecycle ``submit → allocate →
    (optionally) generate → finish`` and records metrics into
    ``self.stats``.
    """

    name: str = "base"

    def __init__(self, store: KVStore) -> None:
        self.store = store
        self.stats = AllocatorStats(name=self.name)
        # Tracks which requests currently own which blocks so we can
        # release them correctly on completion.
        self._req_blocks: Dict[int, Set[int]] = {}

    # ------------------------------------------------------------------ #
    # Lifecycle                                                          #
    # ------------------------------------------------------------------ #

    def on_submit(self, request: Request) -> None:
        """Hook for the moment a request enters the system."""
        self.stats.total_requests += 1
        request.arrival_time = max(request.arrival_time, 0.0)
        request.block_hashes = request.compute_hashes()

    @abstractmethod
    def try_allocate(self, request: Request, now: float) -> bool:
        """Reserve blocks for ``request``.

        Returns True on success. On failure the request is counted as an
        OOM and the simulator may choose to retry, drop, or fall back.
        """

    @abstractmethod
    def release(self, request: Request, now: float) -> None:
        """Free every block owned by ``request`` and record metrics."""

    # ------------------------------------------------------------------ #
    # Helpers                                                            #
    # ------------------------------------------------------------------ #

    def _attach_blocks(self, request: Request, block_ids: Iterable[int]) -> None:
        owned = self._req_blocks.setdefault(request.request_id, set())
        for bid in block_ids:
            owned.add(bid)
        request.allocated_block_ids = list(owned)
        request.hit_block_ids = [
            bid for bid in owned if self.store.get(bid).refcount > 1
        ]

    def _detach_blocks(self, request: Request) -> List[int]:
        return list(self._req_blocks.pop(request.request_id, set()))


# Re-export the time module so allocators can stamp ``now`` consistently.
_now = time.monotonic
