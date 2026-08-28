"""Unit tests for the Wikitext-2 perplexity helper functions."""

import math
import unittest

from adaptive_kv_cache.evaluate_wikitext import (
    _CacheForStorage,
    perplexity_from_nll,
)


class PerplexityFromNLLTests(unittest.TestCase):
    def test_basic(self) -> None:
        mean, ppl = perplexity_from_nll(total_negative_log_likelihood=10.0, count=5)
        self.assertAlmostEqual(mean, 2.0)
        self.assertAlmostEqual(ppl, math.exp(2.0))

    def test_rejects_zero_count(self) -> None:
        with self.assertRaises(ValueError):
            perplexity_from_nll(1.0, 0)

    def test_rejects_negative_count(self) -> None:
        with self.assertRaises(ValueError):
            perplexity_from_nll(1.0, -1)


class CacheForStorageTests(unittest.TestCase):
    def test_returns_stored_bytes(self) -> None:
        cache = _CacheForStorage(stored_bytes=1234)
        self.assertEqual(cache.estimated_storage_bytes(), 1234)


if __name__ == "__main__":
    unittest.main()
