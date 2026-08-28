"""A backend-neutral coordination loop for adaptive KV-cache decoding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .controller import AdaptiveKVController
from .models import PlanChange
from .runtime_monitor import RuntimeMetricsCollector


@dataclass
class AdaptiveDecodeCoordinator:
    """Updates allocation only at explicit decoding intervals.

    An inference engine calls ``before_decode_step`` before writing the next KV
    token. The returned ``PlanChange`` applies to the new token and signals any
    optional background re-quantization work. This separation prevents policy
    bookkeeping from being coupled to a particular Transformers cache API.
    """

    controller: AdaptiveKVController
    metrics: RuntimeMetricsCollector
    update_interval: int = 16

    def __post_init__(self) -> None:
        if self.update_interval <= 0:
            raise ValueError("update_interval must be positive")
        self._last_change: PlanChange | None = None

    @property
    def current_change(self) -> PlanChange | None:
        return self._last_change

    def before_decode_step(
        self,
        sequence_length: int,
        attention_concentration: float | None = None,
        force: bool = False,
    ) -> PlanChange:
        if self._last_change is None or force or sequence_length % self.update_interval == 0:
            observation = self.metrics.sample(sequence_length, attention_concentration)
            self._last_change = self.controller.observe(observation)
        return self._last_change
