"""Reference bridge from Hugging Face Transformers to the adaptive cache.

Use this with greedy, batch-size-one generation. The adapter follows the
current Cache.update contract: it receives one layer's new K/V states, stores
them according to the policy, and returns the materialized tensors required by
attention. A fused CUDA implementation can replace materialization later.
"""

from __future__ import annotations

from typing import Any

from .controller import AdaptiveKVController
from .decoding import AdaptiveDecodeCoordinator
from .memory_measure import MemoryProbe
from .runtime_monitor import RuntimeMetricsCollector
from .torch_backend import AdaptiveKVCache


def make_adaptive_transformers_cache(
    controller: AdaptiveKVController,
    *,
    recent_window: int = 32,
    group_size: int = 64,
    update_interval: int = 16,
    cpu_memory_budget_bytes: int | None = None,
    probe: MemoryProbe | None = None,
) -> Any:
    """Create a Transformers-compatible cache object.

    The import is intentionally local: users can use the controller and tensor
    backend without installing Transformers. ``cpu_memory_budget_bytes`` is
    required only when running on a CPU-only machine. ``probe``, when
    provided, receives end-to-end memory measurements on every ``append`` and
    ``materialize`` call.
    """
    try:
        import torch
        from transformers.cache_utils import Cache
    except ImportError as exc:
        raise RuntimeError("Transformers and PyTorch are required; install `transformers torch`.") from exc

    backend = AdaptiveKVCache(recent_window=recent_window, group_size=group_size, probe=probe)
    collector = RuntimeMetricsCollector(
        backend,
        cpu_memory_budget_bytes=cpu_memory_budget_bytes,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    coordinator = AdaptiveDecodeCoordinator(controller, collector, update_interval=update_interval)

    class AdaptiveTransformersCache(Cache):
        def __init__(self) -> None:
            # Transformers 5.x requires a cache to declare its layer
            # container at construction. This adapter owns storage in
            # ``backend`` instead, so the base container stays empty. The
            # fallback retains compatibility with pre-5.x Cache constructors.
            try:
                super().__init__(layers=[])
            except TypeError:
                super().__init__()
            self._sequence_length = 0
            self._active_plan = None

        def update(self, key_states: Any, value_states: Any, layer_idx: int, cache_kwargs: dict[str, Any] | None = None) -> tuple[Any, Any]:
            if key_states.shape[0] != 1:
                raise NotImplementedError("the reference adaptive cache currently supports batch_size=1")
            if layer_idx == 0:
                self._sequence_length += key_states.shape[-2]
                self._active_plan = coordinator.before_decode_step(self._sequence_length)
            if self._active_plan is None:
                raise RuntimeError("layer 0 must update before subsequent layers")
            backend.append(layer_idx, key_states, value_states, self._active_plan.current)
            return backend.materialize(layer_idx, device=key_states.device)

        def get_seq_length(self, layer_idx: int = 0) -> int:
            return self._sequence_length

        def get_max_cache_shape(self) -> None:
            return None

        def reorder_cache(self, beam_idx: Any) -> None:
            if beam_idx.numel() != 1 or beam_idx.item() != 0:
                raise NotImplementedError("beam search is not supported by the reference adaptive cache")

        @property
        def adaptive_controller(self) -> AdaptiveDecodeCoordinator:
            return coordinator

        @property
        def adaptive_storage_bytes(self) -> int:
            return backend.estimated_storage_bytes()

    return AdaptiveTransformersCache()
