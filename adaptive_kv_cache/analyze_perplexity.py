"""Aggregate static-versus-adaptive perplexity reports."""

from __future__ import annotations

import argparse
import csv
import glob
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class QualitySummary:
    label: str
    static_perplexity: float
    adaptive_perplexity: float
    static_storage_bytes: int
    adaptive_storage_bytes: int
    final_policy: str

    @property
    def perplexity_delta_percent(self) -> float:
        return 100 * (self.adaptive_perplexity / self.static_perplexity - 1)

    @property
    def storage_reduction_percent(self) -> float:
        return 100 * (1 - self.adaptive_storage_bytes / max(1, self.static_storage_bytes))


def load_quality_reports(pattern: str) -> list[QualitySummary]:
    rows: list[QualitySummary] = []
    for raw_path in sorted(glob.glob(pattern)):
        path = Path(raw_path)
        report = json.loads(path.read_text(encoding="utf-8"))
        static, adaptive = report["static"], report["adaptive"]
        rows.append(QualitySummary(
            label=path.stem,
            static_perplexity=float(static["perplexity"]),
            adaptive_perplexity=float(adaptive["perplexity"]),
            static_storage_bytes=int(static["adaptive_kv_storage_bytes"]),
            adaptive_storage_bytes=int(adaptive["adaptive_kv_storage_bytes"]),
            final_policy=str(adaptive["final_policy"]),
        ))
    if not rows:
        raise ValueError("No perplexity reports were found")
    return rows


def write_quality_summary(rows: list[QualitySummary], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "perplexity_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["experiment", "static_perplexity", "adaptive_perplexity", "perplexity_delta_percent", "storage_reduction_percent", "final_policy"])
        for row in rows:
            writer.writerow([row.label, row.static_perplexity, row.adaptive_perplexity, row.perplexity_delta_percent, row.storage_reduction_percent, row.final_policy])
    lines = [
        "# Perplexity Comparison",
        "",
        "| Experiment | Static PPL | Adaptive PPL | PPL delta | KV reduction | Final policy |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(f"| {row.label} | {row.static_perplexity:.3f} | {row.adaptive_perplexity:.3f} | {row.perplexity_delta_percent:+.2f}% | {row.storage_reduction_percent:.2f}% | {row.final_policy} |")
    lines += [
        "",
        "A positive PPL delta means adaptive quantization increased perplexity (worse language-model likelihood); a negative delta means it decreased. Draw conclusions only from representative held-out data and multiple runs.",
        "",
    ]
    (output_dir / "perplexity_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate perplexity reports into a report-ready table.")
    parser.add_argument("--inputs", required=True, help='Glob pattern, e.g. "quality/*.json"')
    parser.add_argument("--output-dir", default="analysis")
    args = parser.parse_args()
    rows = load_quality_reports(args.inputs)
    write_quality_summary(rows, Path(args.output_dir))
    print(f"Wrote {len(rows)} perplexity report(s) to {args.output_dir}")


if __name__ == "__main__":
    main()
