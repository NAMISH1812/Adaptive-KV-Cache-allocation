import unittest

try:
    import torch
except ImportError:
    torch = None

from adaptive_kv_cache.controller import AdaptiveKVController
from adaptive_kv_cache.models import LayerProfile, RuntimeMetrics


@unittest.skipIf(torch is None, "PyTorch is not installed for this interpreter")
class TorchBackendTests(unittest.TestCase):
    def test_quantization_round_trip_has_bounded_error(self) -> None:
        from adaptive_kv_cache.torch_backend import dequantize_tensor, quantize_tensor

        source = torch.linspace(-2.0, 2.0, 130, dtype=torch.float32).reshape(1, 1, 13, 10)
        packed = quantize_tensor(source, bits=4, group_size=32)
        restored = dequantize_tensor(packed)
        self.assertEqual(restored.shape, source.shape)
        # Largest per-group step is 4 / 15; nearest-code rounding gives <= half a step.
        self.assertLessEqual((source - restored).abs().max().item(), (4 / 15) / 2 + 1e-5)
        self.assertLess(packed.storage_bytes, source.numel() * source.element_size())

    def test_cache_keeps_recent_entries_and_materializes_sequence(self) -> None:
        from adaptive_kv_cache.torch_backend import AdaptiveKVCache

        controller = AdaptiveKVController(LayerProfile({0: 10.0}))
        plan = controller.observe(RuntimeMetrics(1024, 0.9, 0, 1_000_000)).current
        cache = AdaptiveKVCache(recent_window=1, group_size=8)
        keys = [torch.full((1, 2, 1, 4), float(i)) for i in range(3)]
        values = [key + 0.5 for key in keys]
        for key, value in zip(keys, values):
            cache.append(0, key, value, plan)

        materialized_k, materialized_v = cache.materialize(0)
        self.assertEqual(materialized_k.shape, (1, 2, 3, 4))
        self.assertTrue(torch.allclose(materialized_k[:, :, -1], keys[-1].squeeze(-2)))
        self.assertTrue(torch.allclose(materialized_v[:, :, -1], values[-1].squeeze(-2)))
        self.assertGreater(cache.estimated_storage_bytes(), 0)


if __name__ == "__main__":
    unittest.main()
