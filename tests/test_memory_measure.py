"""Unit tests for end-to-end KV-cache memory measurement."""

import unittest

import torch

from adaptive_kv_cache.memory_measure import (
    MemoryProbe,
    MemorySample,
    measure_run,
)
from adaptive_kv_cache.torch_backend import AdaptiveKVCache
from adaptive_kv_cache.models import AllocationPlan, PressureLevel


def _plan(num_layers: int) -> AllocationPlan:
    return AllocationPlan(
        pressure=PressureLevel.LOW,
        pressure_score=0.0,
        layer_bits={i: 4 for i in range(num_layers)},
        reason="test",
    )


class MemorySampleTests(unittest.TestCase):
    def test_from_counts_computes_advantage(self) -> None:
        sample = MemorySample.from_counts(stored=100, live=400)
        self.assertEqual(sample.stored_bytes, 100)
        self.assertEqual(sample.live_materialized_bytes, 400)
        self.assertEqual(sample.fused_advantage_bytes, 300)
        self.assertAlmostEqual(sample.fused_advantage_ratio, 0.75)

    def test_from_counts_handles_zero_live(self) -> None:
        sample = MemorySample.from_counts(stored=50, live=0)
        self.assertEqual(sample.fused_advantage_bytes, 0)
        self.assertEqual(sample.fused_advantage_ratio, 0.0)


class MemoryProbeTests(unittest.TestCase):
    def test_records_stored_and_live_bytes(self) -> None:
        torch.manual_seed(0)
        plan = _plan(num_layers=2)
        probe = MemoryProbe()
        cache = AdaptiveKVCache(recent_window=1, group_size=4, probe=probe)
        # Append a few tokens at layer 0; stored bytes should grow.
        for _ in range(3):
            key = torch.randn(1, 1, 2, 4, dtype=torch.float32)
            value = torch.randn(1, 1, 2, 4, dtype=torch.float32)
            cache.append(0, key, value, plan)
        self.assertGreater(probe.peak_stored_bytes, 0)
        # Materialize; the live size should exceed the stored size.
        keys, values = cache.materialize(0, device="cpu")
        probe.record_materialize(keys, values)
        sample = probe.sample()
        self.assertGreater(sample.live_materialized_bytes, 0)
        self.assertGreater(sample.fused_advantage_bytes, 0)

    def test_measure_run_bundles_fields(self) -> None:
        torch.manual_seed(0)
        plan = _plan(num_layers=1)
        probe = MemoryProbe()
        cache = AdaptiveKVCache(recent_window=1, group_size=4, probe=probe)
        for _ in range(2):
            key = torch.randn(1, 1, 1, 4, dtype=torch.float32)
            value = torch.randn(1, 1, 1, 4, dtype=torch.float32)
            cache.append(0, key, value, plan)
        keys, values = cache.materialize(0, device="cpu")
        probe.record_materialize(keys, values)
        run = measure_run(cache, probe, mode="adaptive", final_sequence_length=2)
        self.assertEqual(run.mode, "adaptive")
        self.assertEqual(run.final_sequence_length, 2)
        self.assertGreater(run.peak_stored_bytes, 0)
        self.assertGreater(run.peak_live_materialized_bytes, 0)
        # The run's serialized form is JSON-safe.
        payload = run.to_dict()
        self.assertIn("fused_advantage_bytes", payload)


if __name__ == "__main__":
    unittest.main()
