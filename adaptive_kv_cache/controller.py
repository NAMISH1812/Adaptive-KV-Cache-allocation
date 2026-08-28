"""Adaptive policy: offline importance prior plus runtime pressure control."""

from __future__ import annotations

from dataclasses import dataclass

from .models import AllocationPlan, ImportanceTier, LayerProfile, PlanChange, PressureLevel, RuntimeMetrics


@dataclass(frozen=True)
class PressureConfig:
    """Thresholds for a bounded, interpretable pressure score."""

    medium_threshold: float = 0.55
    high_threshold: float = 0.78
    hysteresis: float = 0.05
    emergency_utilization: float = 0.92
    target_sequence_length: int = 4096
    target_growth_bytes_per_token: int = 2_000_000

    def __post_init__(self) -> None:
        if not 0 < self.medium_threshold < self.high_threshold < 1:
            raise ValueError("thresholds must satisfy 0 < medium < high < 1")
        if not 0 <= self.hysteresis < 0.2:
            raise ValueError("hysteresis must be in [0, 0.2)")
        if not 0 < self.emergency_utilization <= 1:
            raise ValueError("emergency_utilization must be in (0, 1]")


class MemoryPressureEstimator:
    """Converts inexpensive runtime signals into a stable pressure level."""

    def __init__(self, config: PressureConfig | None = None) -> None:
        self.config = config or PressureConfig()

    def score(self, metrics: RuntimeMetrics) -> float:
        seq = min(metrics.sequence_length / self.config.target_sequence_length, 1.0)
        growth = min(metrics.cache_growth_bytes_per_token / self.config.target_growth_bytes_per_token, 1.0)
        # GPU occupancy is intentionally dominant: it is the imminent OOM signal.
        return min(1.0, 0.70 * metrics.gpu_memory_utilization + 0.20 * growth + 0.10 * seq)

    def classify(self, score: float, previous: PressureLevel | None) -> PressureLevel:
        c = self.config
        if previous is PressureLevel.HIGH and score >= c.high_threshold - c.hysteresis:
            return PressureLevel.HIGH
        if previous is PressureLevel.LOW and score <= c.medium_threshold + c.hysteresis:
            return PressureLevel.LOW
        if score >= c.high_threshold:
            return PressureLevel.HIGH
        if score >= c.medium_threshold:
            return PressureLevel.MEDIUM
        return PressureLevel.LOW


class AdaptiveBitAllocator:
    """Produces per-layer bit widths for each pressure regime."""

    _BITS = {
        PressureLevel.LOW: {
            ImportanceTier.CRITICAL: 4,
            ImportanceTier.MODERATE: 3,
            ImportanceTier.LOW: 2,
        },
        PressureLevel.MEDIUM: {
            ImportanceTier.CRITICAL: 3,
            ImportanceTier.MODERATE: 2,
            ImportanceTier.LOW: 2,
        },
    }

    def allocate(self, profile: LayerProfile, pressure: PressureLevel) -> dict[int, int]:
        # At high pressure the policy is intentionally stricter than the
        # medium-pressure policy: retain 3-bit storage only for the single
        # highest-ranked layer. This implements the proposal's "only the most
        # sensitive layers" rule and gives the controller a meaningful final
        # compression mode before offloading becomes necessary.
        if pressure is PressureLevel.HIGH:
            most_sensitive = min(profile.importance, key=lambda layer: (-profile.importance[layer], layer))
            return {layer: 3 if layer == most_sensitive else 2 for layer in profile.importance}
        return {layer: self._BITS[pressure][profile.tier_for(layer)] for layer in profile.importance}


class AdaptiveKVController:
    """Stateful, decoding-interval controller for a KV-cache backend."""

    def __init__(self, profile: LayerProfile, config: PressureConfig | None = None) -> None:
        self.profile = profile
        self.estimator = MemoryPressureEstimator(config)
        self.allocator = AdaptiveBitAllocator()
        self._plan: AllocationPlan | None = None

    @property
    def current_plan(self) -> AllocationPlan | None:
        return self._plan

    def observe(self, metrics: RuntimeMetrics) -> PlanChange:
        score = self.estimator.score(metrics)
        prior_level = self._plan.pressure if self._plan else None
        if metrics.gpu_memory_utilization >= self.estimator.config.emergency_utilization:
            pressure = PressureLevel.HIGH
        else:
            pressure = self.estimator.classify(score, prior_level)
        bits = self.allocator.allocate(self.profile, pressure)
        reason = f"pressure={pressure.value}; score={score:.3f}; memory_util={metrics.gpu_memory_utilization:.1%}"
        new_plan = AllocationPlan(pressure, score, bits, reason)
        old_bits = self._plan.layer_bits if self._plan else {}
        changed = {layer: (old_bits.get(layer), width) for layer, width in bits.items() if old_bits.get(layer) != width}
        change = PlanChange(self._plan, new_plan, changed)
        self._plan = new_plan
        return change
