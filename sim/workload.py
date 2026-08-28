"""Workload generators.

A *workload* is a list of ``WorkloadRequest`` entries that describe who
arrives when, with what prompt, and what output length. Token IDs are
synthetic integers; we never touch a real tokenizer.

Three canonical workloads match the project report:

    * ``MultiUserChat``  – N users, each with a long system prompt, sending
                            short prompts whose prefixes overlap heavily.
    * ``LongContextQA``  – single user hammering 10k-token contexts (no
                            prefix overlap → stresses eviction).
    * ``BurstyMixed``    – heterogeneous mix with bursty arrivals; tests
                            fairness under burst.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Sequence


@dataclass
class WorkloadRequest:
    """One entry in a workload trace."""

    user_id: int
    arrival_time: float
    prompt_len: int         # tokens
    output_len: int         # tokens
    shared_prefix_len: int  # tokens shared with the user's earlier prompts


class Workload:
    """In-memory list of :class:`WorkloadRequest` with helpers."""

    def __init__(self, requests: Sequence[WorkloadRequest]) -> None:
        self.requests = list(requests)

    def __len__(self) -> int:
        return len(self.requests)

    def __iter__(self):
        return iter(self.requests)


# ---------------------------------------------------------------------- #
# Generators                                                              #
# ---------------------------------------------------------------------- #


def multi_user_chat(
    num_users: int = 8,
    requests_per_user: int = 25,
    inter_arrival_mean: float = 0.5,  # seconds
    prompt_len: int = 256,
    output_len: int = 128,
    shared_prefix_len: int = 1024,  # long system prompt shared across user
    rng: Optional[random.Random] = None,
) -> Workload:
    """N users with shared system prompt + short follow-up prompts.

    This is the canonical multi-user workload that exposes prefix-sharing
    benefits: every request's first ``shared_prefix_len`` tokens are
    identical, so a good allocator should hit ~100% on those blocks.
    """
    rng = rng or random.Random(0)
    out: List[WorkloadRequest] = []
    t = 0.0
    for u in range(num_users):
        for _ in range(requests_per_user):
            t += rng.expovariate(1.0 / inter_arrival_mean)
            out.append(
                WorkloadRequest(
                    user_id=u,
                    arrival_time=t,
                    prompt_len=prompt_len,
                    output_len=output_len,
                    shared_prefix_len=shared_prefix_len,
                )
            )
    return Workload(out)


def long_context_qa(
    num_requests: int = 60,
    inter_arrival_mean: float = 1.0,
    prompt_len: int = 8192,
    output_len: int = 256,
    num_users: int = 4,
    rng: Optional[random.Random] = None,
) -> Workload:
    """Few users, very long contexts, no shared prefixes.

    Stresses eviction: each request consumes hundreds of blocks, and the
    adaptive allocator must drop *something* to make room.
    """
    rng = rng or random.Random(1)
    out: List[WorkloadRequest] = []
    t = 0.0
    for i in range(num_requests):
        t += rng.expovariate(1.0 / inter_arrival_mean)
        out.append(
            WorkloadRequest(
                user_id=i % num_users,
                arrival_time=t,
                prompt_len=prompt_len,
                output_len=output_len,
                shared_prefix_len=0,
            )
        )
    return Workload(out)


def bursty_mixed(
    num_users: int = 16,
    duration: float = 60.0,
    base_rate: float = 2.0,  # requests/sec/user
    burst_rate: float = 20.0,
    burst_starts: Sequence[float] = (15.0, 35.0),
    burst_width: float = 3.0,
    prompt_len: int = 384,
    output_len: int = 192,
    shared_prefix_len: int = 512,
    rng: Optional[random.Random] = None,
) -> Workload:
    """Heterogeneous load with two traffic bursts.

    Tests fairness: during a burst, the allocator must avoid letting one
    user hog every block while others starve.
    """
    rng = rng or random.Random(2)
    out: List[WorkloadRequest] = []
    t = 0.0
    while t < duration:
        for u in range(num_users):
            in_burst = any(s <= t <= s + burst_width for s in burst_starts)
            rate = burst_rate if in_burst else base_rate
            t += rng.expovariate(1.0 / (1.0 / rate / num_users))
            out.append(
                WorkloadRequest(
                    user_id=u,
                    arrival_time=min(t, duration),
                    prompt_len=prompt_len,
                    output_len=output_len,
                    shared_prefix_len=shared_prefix_len,
                )
            )
            if t >= duration:
                break
    return Workload(out)


# ---------------------------------------------------------------------- #
# Tokenisation helper                                                    #
# ---------------------------------------------------------------------- #


def materialise_tokens(
    request: WorkloadRequest,
    user_state: dict,
    vocab_size: int = 50_000,
    rng: Optional[random.Random] = None,
) -> List[int]:
    """Turn a :class:`WorkloadRequest` into a token sequence.

    We mimic vLLM token hashing without ever running a real tokenizer:

      * Per-user state stores the long-lived "system prompt" as a list of
        token IDs. The first ``shared_prefix_len`` tokens of every request
        are that system prompt (or a freshly drawn one for users without
        prior history).
      * The remainder of the prompt and all output tokens are random ints
        drawn from ``[0, vocab_size)``. They will not collide across
        requests, which is what we want for *non*-shared blocks.

    Identical prefixes → identical SHA-1 hashes → prefix hits. Random
    suffixes → fresh allocations.
    """
    rng = rng or random.Random(0)
    user_id = request.user_id

    if "system" not in user_state:
        user_state["system"] = [
            rng.randrange(vocab_size) for _ in range(request.shared_prefix_len)
        ]
    if len(user_state["system"]) < request.shared_prefix_len:
        # Top up if a later request asks for a longer prefix than the
        # first one established.
        extra = request.shared_prefix_len - len(user_state["system"])
        user_state["system"].extend(rng.randrange(vocab_size) for _ in range(extra))

    shared = list(user_state["system"][: request.shared_prefix_len])
    rest = [rng.randrange(vocab_size) for _ in range(request.prompt_len)]
    return shared + rest
