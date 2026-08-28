"""Typed domain objects used by the adaptive allocation policy."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping


class PressureLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ImportanceTier(str, Enum):
    CRITICAL = "critical"
    MODERATE = "moderate"
    LOW = "low"


@dataclass(frozen=True)
class RuntimeMetrics:
    """Cheap statistics sampled after a decoding interval.

    ``attention_concentration`` is optional because calculating attention
    statistics can be expensive in some inference engines. It ranges from 0
    (diffuse attention) to 1 (highly concentrated attention).
    """

    sequence_length: int
    gpu_memory_utilization: float
    kv_cache_bytes: int
    cache_growth_bytes_per_token: int
    attention_concentration: float | None = None

    def __post_init__(self) -> None:
        if self.sequence_length < 0 or self.kv_cache_bytes < 0:
            raise ValueError("sequence length and cache bytes must be non-negative")
        if self.cache_growth_bytes_per_token < 0:
            raise ValueError("cache growth must be non-negative")
        if not 0.0 <= self.gpu_memory_utilization <= 1.0:
            raise ValueError("gpu_memory_utilization must be in [0, 1]")
        if self.attention_concentration is not None and not 0.0 <= self.attention_concentration <= 1.0:
            raise ValueError("attention_concentration must be in [0, 1]")


@dataclass(frozen=True)
class LayerProfile:
    """Offline importance scores indexed by transformer-layer index."""

    importance: Mapping[int, float]

    def __post_init__(self) -> None:
        if not self.importance:
            raise ValueError("at least one layer importance score is required")
        if any(layer < 0 for layer in self.importance):
            raise ValueError("layer indices must be non-negative")
        if any(score < 0 for score in self.importance.values()):
            raise ValueError("importance scores must be non-negative")

    def tier_for(self, layer: int) -> ImportanceTier:
        """Map score rank to a stable layer tier.

        The highest third of layers are critical, the next third moderate, and
        the rest low importance. Ranking avoids assumptions about gradient
        score scale across models.
        """
        if layer not in self.importance:
            raise KeyError(f"layer {layer} is missing from the profile")
        ordered = sorted(self.importance, key=lambda idx: (-self.importance[idx], idx))
        position = ordered.index(layer)
        count = len(ordered)
        if position < max(1, (count + 2) // 3):
            return ImportanceTier.CRITICAL
        if position < max(2, (2 * count + 2) // 3):
            return ImportanceTier.MODERATE
        return ImportanceTier.LOW


@dataclass(frozen=True)
class AllocationPlan:
    pressure: PressureLevel
    pressure_score: float
    layer_bits: Mapping[int, int]
    reason: str

    def __post_init__(self) -> None:
        if any(bits not in (2, 3, 4) for bits in self.layer_bits.values()):
            raise ValueError("only 2-, 3-, and 4-bit allocation is supported")


@dataclass(frozen=True)
class PlanChange:
    """Difference between two plans.

    ``layers_needing_requantization`` is advisory. A production backend can
    defer it, while applying the new precision to future KV tokens immediately.
    """

    previous: AllocationPlan | None
    current: AllocationPlan
    changed_layers: Mapping[int, tuple[int | None, int]]

    @property
    def layers_needing_requantization(self) -> tuple[int, ...]:
        return tuple(self.changed_layers)
