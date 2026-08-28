"""Run a short pressure-transition demonstration."""

from .controller import AdaptiveKVController
from .models import LayerProfile, RuntimeMetrics
from .simulator import KVCacheSimulator


def main() -> None:
    controller = AdaptiveKVController(LayerProfile({i: 12 - i for i in range(12)}))
    cache = KVCacheSimulator(num_heads=32, head_dim=128)
    for step, utilization in enumerate((0.42, 0.64, 0.85, 0.72), start=1):
        change = controller.observe(RuntimeMetrics(
            sequence_length=step * 1_024,
            gpu_memory_utilization=utilization,
            kv_cache_bytes=cache.estimated_bytes(),
            cache_growth_bytes_per_token=1_200_000,
        ))
        cache.append_token(change.current)
        print(f"step={step} {change.current.reason} bits={dict(change.current.layer_bits)}")
    print(f"estimated cache: {cache.estimated_bytes():,} bytes for {cache.token_count} tokens")


if __name__ == "__main__":
    main()
