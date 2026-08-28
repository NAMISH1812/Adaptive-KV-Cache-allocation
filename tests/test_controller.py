import unittest

from adaptive_kv_cache.controller import AdaptiveKVController, PressureConfig
from adaptive_kv_cache.models import LayerProfile, PressureLevel, RuntimeMetrics
from adaptive_kv_cache.simulator import KVCacheSimulator
from adaptive_kv_cache.packing import pack_unsigned, unpack_unsigned
from adaptive_kv_cache.static_controller import StaticKVController


class AdaptiveControllerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.controller = AdaptiveKVController(LayerProfile({0: 9.0, 1: 6.0, 2: 3.0}))

    def test_low_pressure_preserves_critical_layer(self) -> None:
        change = self.controller.observe(RuntimeMetrics(100, 0.30, 0, 100_000))
        self.assertEqual(change.current.pressure, PressureLevel.LOW)
        self.assertEqual(change.current.layer_bits, {0: 4, 1: 3, 2: 2})

    def test_high_pressure_compresses_noncritical_layers(self) -> None:
        change = self.controller.observe(RuntimeMetrics(4096, 0.95, 1, 2_000_000))
        self.assertEqual(change.current.pressure, PressureLevel.HIGH)
        self.assertEqual(change.current.layer_bits, {0: 3, 1: 2, 2: 2})

    def test_emergency_memory_utilization_forces_high_pressure(self) -> None:
        change = self.controller.observe(RuntimeMetrics(1, 0.95, 1, 0))
        self.assertEqual(change.current.pressure, PressureLevel.HIGH)

    def test_high_pressure_preserves_only_the_most_sensitive_layer(self) -> None:
        controller = AdaptiveKVController(LayerProfile({0: 9.0, 1: 8.0, 2: 7.0, 3: 1.0}))
        change = controller.observe(RuntimeMetrics(4096, 0.95, 1, 2_000_000))
        self.assertEqual(change.current.layer_bits, {0: 3, 1: 2, 2: 2, 3: 2})

    def test_hysteresis_prevents_immediate_high_to_medium_drop(self) -> None:
        self.controller.observe(RuntimeMetrics(4096, 0.95, 0, 2_000_000))
        change = self.controller.observe(RuntimeMetrics(4096, 0.82, 0, 1_600_000))
        self.assertEqual(change.current.pressure, PressureLevel.HIGH)

    def test_simulator_tracks_plan_at_write_time(self) -> None:
        low = self.controller.observe(RuntimeMetrics(1, 0.2, 0, 0)).current
        high = self.controller.observe(RuntimeMetrics(4096, 0.95, 0, 2_000_000)).current
        cache = KVCacheSimulator(num_heads=1, head_dim=1)
        cache.append_token(low)
        cache.append_token(high)
        # Sum bits = (4+3+2) + (3+2+2) = 16; K/V => 32 bits = 4 bytes.
        self.assertEqual(cache.estimated_bytes(), 4)

    def test_invalid_utilization_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RuntimeMetrics(1, 1.01, 0, 0)

    def test_bit_packing_round_trip(self) -> None:
        for bits, values in ((2, [0, 3, 1, 2, 0]), (3, [0, 7, 1, 4, 2]), (4, [0, 15, 1, 8, 2])):
            self.assertEqual(unpack_unsigned(pack_unsigned(values, bits), len(values), bits), values)

    def test_static_baseline_does_not_reallocate_under_pressure(self) -> None:
        baseline = StaticKVController(LayerProfile({0: 9.0, 1: 6.0, 2: 3.0}))
        low = baseline.observe(RuntimeMetrics(1, 0.1, 0, 0))
        high = baseline.observe(RuntimeMetrics(4096, 1.0, 1_000_000, 2_000_000))
        self.assertEqual(low.current.layer_bits, {0: 4, 1: 3, 2: 2})
        self.assertEqual(high.current.layer_bits, low.current.layer_bits)


if __name__ == "__main__":
    unittest.main()
