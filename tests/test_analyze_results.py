import json
import tempfile
import unittest
from pathlib import Path

from adaptive_kv_cache.analyze_results import load_reports, write_assets
from adaptive_kv_cache.evaluate_perplexity import perplexity_from_nll
from adaptive_kv_cache.analyze_perplexity import load_quality_reports, write_quality_summary


class AnalysisTests(unittest.TestCase):
    def test_perplexity_from_mean_nll(self) -> None:
        mean, perplexity = perplexity_from_nll(2 * 0.6931471805599453, 2)
        self.assertAlmostEqual(mean, 0.6931471805599453)
        self.assertAlmostEqual(perplexity, 2.0)

    def test_writes_report_assets(self) -> None:
        report = {
            "static": {"adaptive_kv_storage_bytes": 1000, "tokens_per_second": 10.0},
            "adaptive": {"adaptive_kv_storage_bytes": 600, "tokens_per_second": 8.0, "final_policy": "pressure=high"},
            "greedy_token_agreement": 0.95,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "run.json"
            input_path.write_text(json.dumps(report), encoding="utf-8")
            rows = load_reports([str(input_path)])
            write_assets(rows, root / "analysis")
            self.assertAlmostEqual(rows[0].storage_reduction_percent, 40.0)
            self.assertTrue((root / "analysis" / "comparison_summary.md").exists())
            self.assertTrue((root / "analysis" / "comparison_interpretation.md").exists())
            self.assertTrue((root / "analysis" / "comparison_charts.svg").exists())

    def test_writes_perplexity_summary(self) -> None:
        report = {
            "static": {"perplexity": 10, "adaptive_kv_storage_bytes": 1000},
            "adaptive": {"perplexity": 11, "adaptive_kv_storage_bytes": 800, "final_policy": "pressure=high"},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "quality.json"
            input_path.write_text(json.dumps(report), encoding="utf-8")
            rows = load_quality_reports(str(input_path))
            write_quality_summary(rows, root / "analysis")
            self.assertAlmostEqual(rows[0].perplexity_delta_percent, 10.0)
            self.assertTrue((root / "analysis" / "perplexity_summary.md").exists())


if __name__ == "__main__":
    unittest.main()
