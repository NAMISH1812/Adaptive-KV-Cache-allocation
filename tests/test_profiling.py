import unittest

from adaptive_kv_cache.profiling import GradientLayerProfiler


class _Parameter:
    pass


class _Model:
    def named_parameters(self):
        return [
            ("model.layers.0.self_attn.k_proj.weight", _Parameter()),
            ("model.layers.0.self_attn.v_proj.weight", _Parameter()),
            ("model.layers.1.self_attn.k_proj.weight", _Parameter()),
            ("model.layers.1.self_attn.v_proj.weight", _Parameter()),
            ("model.layers.1.mlp.up_proj.weight", _Parameter()),
        ]


class ProfilingTests(unittest.TestCase):
    def test_finds_only_kv_projection_weights(self) -> None:
        profiler = GradientLayerProfiler(_Model(), tokenizer=object())
        self.assertEqual([layer for layer, _ in profiler._parameters], [0, 0, 1, 1])


if __name__ == "__main__":
    unittest.main()
