import unittest

try:
    import torch
except ImportError:
    torch = None

from adaptive_kv_cache.controller import AdaptiveKVController
from adaptive_kv_cache.models import LayerProfile


class _FakeCache:
    def __init__(self, size: int = 0) -> None:
        self.size = size

    def estimated_storage_bytes(self) -> int:
        return self.size


@unittest.skipIf(torch is None, "PyTorch is not installed for this interpreter")
class RuntimeMonitorTests(unittest.TestCase):
    def test_cpu_metrics_and_growth_are_collected(self) -> None:
        from adaptive_kv_cache.runtime_monitor import RuntimeMetricsCollector

        cache = _FakeCache(100)
        collector = RuntimeMetricsCollector(cache, cpu_memory_budget_bytes=1_000, device=torch.device("cpu"))
        first = collector.sample(10)
        cache.size = 300
        second = collector.sample(20)
        self.assertEqual(first.cache_growth_bytes_per_token, 0)
        self.assertEqual(second.cache_growth_bytes_per_token, 20)
        self.assertAlmostEqual(second.gpu_memory_utilization, 0.3)

    def test_coordinator_updates_only_at_its_interval(self) -> None:
        from adaptive_kv_cache.decoding import AdaptiveDecodeCoordinator
        from adaptive_kv_cache.runtime_monitor import RuntimeMetricsCollector

        collector = RuntimeMetricsCollector(_FakeCache(), cpu_memory_budget_bytes=1_000, device=torch.device("cpu"))
        coordinator = AdaptiveDecodeCoordinator(AdaptiveKVController(LayerProfile({0: 1.0})), collector, update_interval=4)
        initial = coordinator.before_decode_step(1)
        self.assertIs(coordinator.before_decode_step(3), initial)
        self.assertIsNot(coordinator.before_decode_step(4), initial)


if __name__ == "__main__":
    unittest.main()
