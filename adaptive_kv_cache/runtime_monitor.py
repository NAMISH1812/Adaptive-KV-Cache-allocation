"""Runtime metric collection for an adaptive decoding loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .models import RuntimeMetrics


class CacheSizeProvider(Protocol):
    def estimated_storage_bytes(self) -> int: ...


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for runtime metric collection") from exc
    return torch


@dataclass
class RuntimeMetricsCollector:
    """Samples cache growth and accelerator occupancy during generation.

    On CUDA, utilization is based on allocated bytes relative to total device
    memory. For CPU-only development, provide ``cpu_memory_budget_bytes``; the
    cache-to-budget ratio supplies a deterministic pressure signal.
    """

    cache: CacheSizeProvider
    cpu_memory_budget_bytes: int | None = None
    device: Any | None = None
    _previous_cache_bytes: int | None = None
    _previous_sequence_length: int | None = None

    def __post_init__(self) -> None:
        torch = _torch()
        if self.device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu" and (self.cpu_memory_budget_bytes is None or self.cpu_memory_budget_bytes <= 0):
            raise ValueError("cpu_memory_budget_bytes is required for CPU-only monitoring")

    def sample(self, sequence_length: int, attention_concentration: float | None = None) -> RuntimeMetrics:
        if sequence_length < 0:
            raise ValueError("sequence_length must be non-negative")
        cache_bytes = self.cache.estimated_storage_bytes()
        if self._previous_cache_bytes is None or self._previous_sequence_length is None:
            growth = 0
        else:
            tokens = max(1, sequence_length - self._previous_sequence_length)
            growth = max(0, (cache_bytes - self._previous_cache_bytes) // tokens)
        utilization = self._memory_utilization(cache_bytes)
        self._previous_cache_bytes = cache_bytes
        self._previous_sequence_length = sequence_length
        return RuntimeMetrics(
            sequence_length=sequence_length,
            gpu_memory_utilization=utilization,
            kv_cache_bytes=cache_bytes,
            cache_growth_bytes_per_token=growth,
            attention_concentration=attention_concentration,
        )

    def _memory_utilization(self, cache_bytes: int) -> float:
        torch = _torch()
        if self.device.type == "cuda":
            properties = torch.cuda.get_device_properties(self.device)
            allocated = torch.cuda.memory_allocated(self.device)
            return min(1.0, allocated / properties.total_memory)
        assert self.cpu_memory_budget_bytes is not None
        return min(1.0, cache_bytes / self.cpu_memory_budget_bytes)
