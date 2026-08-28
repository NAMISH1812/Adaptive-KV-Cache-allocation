"""End-to-end KV-cache memory measurement for the reference backend.

The reference backend in :mod:`adaptive_kv_cache.torch_backend` is a
*correctness* reference, not a fused CUDA kernel. Two byte counts are therefore
meaningful and routinely confused:

* ``stored_bytes`` — packed codes plus per-group scales and offsets, plus the
  full-precision ``recent_window``. This is what would be resident in GPU
  memory if a fused kernel kept the cache packed at rest.
* ``live_materialized_bytes`` — the full-precision K/V tensors that the
  reference backend reconstructs in :meth:`AdaptiveKVCache.materialize` so
  that attention can use plain ``torch.matmul``. The fused kernel would not
  allocate this buffer.

This module exposes :class:`MemorySample` and a small :class:`MemoryProbe`
class that samples both numbers around a decoding step. The same
``MemoryProbe`` can be installed in :class:`AdaptiveKVCache` via the
``probe`` constructor argument, so every ``append`` and ``materialize`` call
updates the peak live size without changing the cache's own accounting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .torch_backend import AdaptiveKVCache


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for memory measurement") from exc
    return torch


@dataclass(frozen=True)
class MemorySample:
    """A single point-in-time measurement of a reference backend."""

    stored_bytes: int
    """Bytes that would be resident in GPU memory with a fused kernel (packed)."""

    live_materialized_bytes: int
    """Peak full-precision K/V bytes the reference backend has materialized."""

    fused_advantage_bytes: int
    """``live_materialized_bytes - stored_bytes``; size of the buffer a fused
    kernel would *not* need to allocate."""

    fused_advantage_ratio: float
    """``fused_advantage_bytes / live_materialized_bytes`` (zero if no live
    materialization has happened yet)."""

    @classmethod
    def from_counts(cls, stored: int, live: int) -> "MemorySample":
        advantage = max(0, live - stored)
        ratio = advantage / live if live > 0 else 0.0
        return cls(
            stored_bytes=stored,
            live_materialized_bytes=live,
            fused_advantage_bytes=advantage,
            fused_advantage_ratio=ratio,
        )

    def to_dict(self) -> dict[str, float | int]:
        return {
            "stored_bytes": self.stored_bytes,
            "live_materialized_bytes": self.live_materialized_bytes,
            "fused_advantage_bytes": self.fused_advantage_bytes,
            "fused_advantage_ratio": self.fused_advantage_ratio,
        }


class MemoryProbe:
    """Tracks stored and live-materialized bytes for a single cache.

    Install with ``AdaptiveKVCache(..., probe=probe)``. The probe observes the
    cache's own ``estimated_storage_bytes()`` after every :meth:`append` and the
    size of the buffers created by :meth:`materialize`, so the peak live size
    is recorded without changing the cache's own (packed) accounting.
    """

    def __init__(self) -> None:
        self.peak_stored_bytes: int = 0
        self.peak_live_materialized_bytes: int = 0
        self.total_materialized_buffers: int = 0
        self.total_materialized_bytes: int = 0
        self._saw_append: bool = False

    def record_append(self, cache: AdaptiveKVCache) -> None:
        stored = cache.estimated_storage_bytes()
        self.peak_stored_bytes = max(self.peak_stored_bytes, stored)
        self._saw_append = True

    def record_materialize(self, key_tensor: Any, value_tensor: Any) -> None:
        torch = _torch()
        live = key_tensor.numel() * key_tensor.element_size() + value_tensor.numel() * value_tensor.element_size()
        self.peak_live_materialized_bytes = max(self.peak_live_materialized_bytes, live)
        self.total_materialized_buffers += 2
        self.total_materialized_bytes += live

    def sample(self) -> MemorySample:
        if not self._saw_append:
            return MemorySample.from_counts(0, 0)
        return MemorySample.from_counts(self.peak_stored_bytes, self.peak_live_materialized_bytes)

    def reset(self) -> None:
        self.peak_stored_bytes = 0
        self.peak_live_materialized_bytes = 0
        self.total_materialized_buffers = 0
        self.total_materialized_bytes = 0
        self._saw_append = False


@dataclass
class MeasuredRun:
    """Bundle of memory measurements for a complete generation run."""

    mode: str
    final_sequence_length: int
    final_storage_bytes: int
    peak_stored_bytes: int
    peak_live_materialized_bytes: int
    fused_advantage_bytes: int
    fused_advantage_ratio: float
    total_materialized_buffers: int
    total_materialized_bytes: int

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "mode": self.mode,
            "final_sequence_length": self.final_sequence_length,
            "final_storage_bytes": self.final_storage_bytes,
            "peak_stored_bytes": self.peak_stored_bytes,
            "peak_live_materialized_bytes": self.peak_live_materialized_bytes,
            "fused_advantage_bytes": self.fused_advantage_bytes,
            "fused_advantage_ratio": self.fused_advantage_ratio,
            "total_materialized_buffers": self.total_materialized_buffers,
            "total_materialized_bytes": self.total_materialized_bytes,
        }


def measure_run(
    cache: AdaptiveKVCache,
    probe: MemoryProbe,
    mode: str,
    final_sequence_length: int,
) -> MeasuredRun:
    """Build a :class:`MeasuredRun` from a cache and a probe at run end."""
    sample = probe.sample()
    return MeasuredRun(
        mode=mode,
        final_sequence_length=final_sequence_length,
        final_storage_bytes=cache.estimated_storage_bytes(),
        peak_stored_bytes=sample.stored_bytes,
        peak_live_materialized_bytes=sample.live_materialized_bytes,
        fused_advantage_bytes=sample.fused_advantage_bytes,
        fused_advantage_ratio=sample.fused_advantage_ratio,
        total_materialized_buffers=probe.total_materialized_buffers,
        total_materialized_bytes=probe.total_materialized_bytes,
    )
