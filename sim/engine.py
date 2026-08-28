"""Discrete-time simulator engine.

The simulator drives a :class:`BaseAllocator` through a workload. It is
deliberately simple — there is no GPU, no batching, no model. We track
TTFT, completion, prefix hits, and per-user throughput so the four
allocators can be compared apples-to-apples.

Time model
----------
The clock advances in fixed ``time_step`` increments. At each step the
engine:

    1. Drains the arrival queue (Poisson process).
    2. Calls ``allocator.try_allocate`` for each new request.
    3. Advances every in-flight request by ``time_step / per_token_cost``
       tokens of "decoded" output.
    4. Releases blocks for finished requests.

There is no batching — every in-flight request gets equal GPU share.
This is intentionally unrealistic (real serving does continuous batching)
but isolates the *allocator* effect from the *batcher* effect.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

from kv_alloc import (
    AdaptiveLRUAllocator,
    BaseAllocator,
    KVStore,
    PrefixSharingAllocator,
    Request,
    StaticBudgetAllocator,
    UnifiedStaticAllocator,
)
from sim.workload import Workload, WorkloadRequest, materialise_tokens


@dataclass
class SimConfig:
    """Tunable parameters for one simulation run."""

    num_blocks: int = 4096           # ~64K-token KV cache at 16 tokens/block
    num_users: int = 8
    time_step: float = 0.01          # seconds
    per_token_cost: float = 0.02     # simulated decode latency per token
    alloc_penalty: float = 0.005     # extra latency per freshly-allocated block
    hit_reward: float = 0.002        # latency saved per shared block
    max_in_flight: int = 256
    seed: int = 0


@dataclass
class SimResult:
    """What we keep around after a run for plotting/reporting."""

    allocator_name: str
    workload_name: str
    duration: float
    completed: int
    oom_events: int
    mean_ttft: float
    p99_ttft: float
    throughput: float
    hit_rate: float
    evictions: int
    final_utilization: float
    per_user_completed: Dict[int, int]


class Simulator:
    """Run a single (allocator, workload, config) triple."""

    def __init__(self, config: SimConfig) -> None:
        self.config = config
        self.rng = random.Random(config.seed)
        self.now = 0.0
        self._next_request_id = 0
        self._user_state: Dict[int, dict] = {}
        # Track the *original* prompt and output lengths per request,
        # so we can decide completion without depending on the live
        # (mutating) ``token_ids`` tuple.
        self._prompt_len: Dict[int, int] = {}
        self._output_len: Dict[int, int] = {}
        # Per-request token counter: how many *output* tokens we've
        # generated so far (decoded).
        self._output_done: Dict[int, int] = {}
        # Map request_id → Request, for in-flight tracking.
        self._in_flight: Dict[int, Request] = {}
        # Arrival queue: list of (arrival_time, WorkloadRequest).
        self._arrivals: List[Tuple[float, WorkloadRequest]] = []

    # ------------------------------------------------------------------ #
    # Public entry point                                                 #
    # ------------------------------------------------------------------ #

    def run(
        self,
        workload: Workload,
        allocator: BaseAllocator,
        workload_name: str = "unnamed",
    ) -> SimResult:
        self._reset()
        self._arrivals = [(r.arrival_time, r) for r in workload.requests]
        self._arrivals.sort(key=lambda x: x[0])

        end_time = (
            self._arrivals[-1][0] + 30.0 if self._arrivals else 10.0
        )

        while self.now < end_time and (
            self._arrivals or self._in_flight
        ):
            self._maybe_submit(allocator)
            self._advance_decode(allocator)
            self.now += self.config.time_step

        # Free anything still in flight at end-of-run so utilisation
        # numbers are accurate.
        for req in list(self._in_flight.values()):
            allocator.release(req, self.now)
        self._in_flight.clear()

        allocator.stats.final_utilization = (
            allocator.store.used_count / allocator.store.num_blocks
        )

        return SimResult(
            allocator_name=allocator.name,
            workload_name=workload_name,
            duration=self.now,
            completed=allocator.stats.completed_requests,
            oom_events=allocator.stats.oom_events,
            mean_ttft=allocator.stats.mean_ttft,
            p99_ttft=allocator.stats.p99_ttft,
            throughput=allocator.stats.throughput_tokens_per_sec(self.now),
            hit_rate=allocator.stats.hit_rate,
            evictions=allocator.stats.evictions,
            final_utilization=allocator.stats.final_utilization,
            per_user_completed=dict(allocator.stats.per_user_completed),
        )

    # ------------------------------------------------------------------ #
    # Internals                                                          #
    # ------------------------------------------------------------------ #

    def _reset(self) -> None:
        self.now = 0.0
        self._next_request_id = 0
        self._user_state.clear()
        self._prompt_len.clear()
        self._output_len.clear()
        self._output_done.clear()
        self._in_flight.clear()
        self._arrivals.clear()

    def _maybe_submit(self, allocator: BaseAllocator) -> None:
        while self._arrivals and self._arrivals[0][0] <= self.now:
            _, wreq = self._arrivals.pop(0)
            if len(self._in_flight) >= self.config.max_in_flight:
                allocator.stats.oom_events += 1
                continue
            tokens = materialise_tokens(
                wreq, self._user_state.setdefault(wreq.user_id, {}),
                rng=self.rng,
            )
            req = Request(
                request_id=self._next_request_id,
                user_id=wreq.user_id,
                token_ids=tuple(tokens),
                arrival_time=self.now,
                prompt_len=len(tokens),
                output_len=wreq.output_len,
            )
            self._next_request_id += 1
            self._prompt_len[req.request_id] = len(tokens)
            self._output_len[req.request_id] = wreq.output_len
            self._output_done[req.request_id] = 0

            allocator.on_submit(req)
            if allocator.try_allocate(req, self.now):
                # TTFT: proportional to fresh allocations, reduced by hits.
                fresh = len(req.allocated_block_ids) - len(req.hit_block_ids)
                ttft = max(
                    self.config.time_step,
                    fresh * self.config.alloc_penalty
                    - len(req.hit_block_ids) * self.config.hit_reward,
                )
                allocator.stats.record_ttft(ttft)
                self._in_flight[req.request_id] = req

    def _advance_decode(self, allocator: BaseAllocator) -> None:
        if not self._in_flight:
            return
        # Each request gets an equal share of the step.
        tokens_per_step = self.config.time_step / self.config.per_token_cost
        finished: List[Request] = []
        for req in self._in_flight.values():
            self._output_done[req.request_id] += tokens_per_step
            if self._output_done[req.request_id] >= self._output_len[req.request_id]:
                finished.append(req)
        for req in finished:
            output_generated = int(self._output_done[req.request_id])
            allocator.release(req, self.now)
            allocator.stats.completed_requests += 1
            allocator.stats.completed_tokens += output_generated
            allocator.stats.per_user_completed[req.user_id] = (
                allocator.stats.per_user_completed.get(req.user_id, 0) + 1
            )
            req.finish_time = self.now
            del self._in_flight[req.request_id]


# ---------------------------------------------------------------------- #
# Convenience: build the four allocators                                 #
# ---------------------------------------------------------------------- #


def build_allocator(name: str, config: SimConfig) -> BaseAllocator:
    """Construct an allocator by name for the given config."""
    store = KVStore(num_blocks=config.num_blocks)
    if name == "unified_static":
        return UnifiedStaticAllocator(store)
    if name == "prefix_sharing":
        return PrefixSharingAllocator(store)
    if name == "static_budget":
        return StaticBudgetAllocator(store, num_users=config.num_users)
    if name == "adaptive_lru":
        return AdaptiveLRUAllocator(store, num_users=config.num_users)
    raise ValueError(f"unknown allocator: {name}")
