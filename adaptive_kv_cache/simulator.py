"""A deterministic KV-cache simulator for validating allocation decisions."""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import AllocationPlan


@dataclass
class KVCacheSimulator:
    """Estimates storage for a batch-size-one decoder KV cache.

    New tokens use the active plan. Older token blocks retain the precision at
    which they were written, making re-quantization costs explicit rather than
    hiding them in the controller.
    """

    num_heads: int
    head_dim: int
    _token_plans: list[dict[int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.num_heads <= 0 or self.head_dim <= 0:
            raise ValueError("num_heads and head_dim must be positive")

    def append_token(self, plan: AllocationPlan) -> None:
        self._token_plans.append(dict(plan.layer_bits))

    def estimated_bytes(self) -> int:
        # K and V tensors: 2 * heads * head_dim values per layer per token.
        total_bits = sum(sum(layer_bits.values()) for layer_bits in self._token_plans)
        return (2 * self.num_heads * self.head_dim * total_bits + 7) // 8

    @property
    def token_count(self) -> int:
        return len(self._token_plans)
