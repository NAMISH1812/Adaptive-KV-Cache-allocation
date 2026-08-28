import unittest

from adaptive_kv_cache.run_experiment_matrix import _parse_ints, _safe_label


class MatrixTests(unittest.TestCase):
    def test_parses_positive_integer_lists(self) -> None:
        self.assertEqual(_parse_ints("64, 128", "lengths"), [64, 128])

    def test_rejects_nonpositive_values(self) -> None:
        with self.assertRaises(ValueError):
            _parse_ints("0, 64", "lengths")

    def test_safe_file_label(self) -> None:
        self.assertEqual(_safe_label("KV cache: memory!"), "kv-cache-memory")


if __name__ == "__main__":
    unittest.main()
