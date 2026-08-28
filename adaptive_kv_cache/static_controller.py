"""Fixed layer-wise allocation baseline matching the KVmix-style policy."""

from __future__ import annotations

from .controller import AdaptiveBitAllocator
from .models import AllocationPlan, LayerProfile, PlanChange, PressureLevel, RuntimeMetrics


class StaticKVController:
    """Returns one offline-derived allocation for every inference request.

    This is the experimental baseline: it uses the same offline importance
    ranking as the adaptive policy but never changes allocation at runtime.
    """

    def __init__(self, profile: LayerProfile) -> None:
        self.profile = profile
        self.allocator = AdaptiveBitAllocator()
        plan = AllocationPlan(
            pressure=PressureLevel.LOW,
            pressure_score=0.0,
            layer_bits=self.allocator.allocate(profile, PressureLevel.LOW),
            reason="static offline allocation",
        )
        self._change = PlanChange(None, plan, {layer: (None, bits) for layer, bits in plan.layer_bits.items()})

    @property
    def current_plan(self) -> AllocationPlan:
        return self._change.current

    def observe(self, metrics: RuntimeMetrics) -> PlanChange:
        return self._change
