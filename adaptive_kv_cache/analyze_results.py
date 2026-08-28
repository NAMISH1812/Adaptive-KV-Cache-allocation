"""Aggregate static-versus-adaptive experiment reports into report-ready assets."""

from __future__ import annotations

import argparse
import csv
import glob
import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class ExperimentSummary:
    label: str
    static_storage_bytes: int
    adaptive_storage_bytes: int
    static_tokens_per_second: float
    adaptive_tokens_per_second: float
    static_peak_live_bytes: int
    adaptive_peak_live_bytes: int
    adaptive_fused_advantage_bytes: int
    adaptive_fused_advantage_ratio: float
    token_agreement: float
    final_policy: str

    @property
    def storage_reduction_percent(self) -> float:
        return 100 * (1 - self.adaptive_storage_bytes / max(1, self.static_storage_bytes))

    @property
    def throughput_delta_percent(self) -> float:
        return 100 * (self.adaptive_tokens_per_second / max(1e-9, self.static_tokens_per_second) - 1)


def load_reports(paths: Iterable[str]) -> list[ExperimentSummary]:
    rows: list[ExperimentSummary] = []
    for path_string in paths:
        path = Path(path_string)
        data = json.loads(path.read_text(encoding="utf-8"))
        static, adaptive = data["static"], data["adaptive"]
        rows.append(ExperimentSummary(
            label=path.stem,
            static_storage_bytes=int(static["adaptive_kv_storage_bytes"]),
            adaptive_storage_bytes=int(adaptive["adaptive_kv_storage_bytes"]),
            static_tokens_per_second=float(static["tokens_per_second"]),
            adaptive_tokens_per_second=float(adaptive["tokens_per_second"]),
            static_peak_live_bytes=int(static.get("peak_live_materialized_bytes", 0)),
            adaptive_peak_live_bytes=int(adaptive.get("peak_live_materialized_bytes", 0)),
            adaptive_fused_advantage_bytes=int(adaptive.get("fused_advantage_bytes", 0)),
            adaptive_fused_advantage_ratio=float(adaptive.get("fused_advantage_ratio", 0.0)),
            token_agreement=float(data["greedy_token_agreement"]),
            final_policy=str(adaptive["final_policy"]),
        ))
    if not rows:
        raise ValueError("No experiment report files were found")
    return rows


def write_assets(rows: list[ExperimentSummary], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(rows, output_dir / "comparison_summary.csv")
    (output_dir / "comparison_summary.md").write_text(_markdown(rows), encoding="utf-8")
    (output_dir / "comparison_interpretation.md").write_text(_interpretation(rows), encoding="utf-8")
    (output_dir / "comparison_charts.svg").write_text(_svg(rows), encoding="utf-8")


def _write_csv(rows: list[ExperimentSummary], path: Path) -> None:
    fields = [
        "experiment", "static_storage_bytes", "adaptive_storage_bytes", "storage_reduction_percent",
        "static_tokens_per_second", "adaptive_tokens_per_second", "throughput_delta_percent",
        "static_peak_live_bytes", "adaptive_peak_live_bytes", "adaptive_fused_advantage_bytes", "adaptive_fused_advantage_ratio",
        "greedy_token_agreement", "final_policy",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "experiment": row.label,
                "static_storage_bytes": row.static_storage_bytes,
                "adaptive_storage_bytes": row.adaptive_storage_bytes,
                "storage_reduction_percent": f"{row.storage_reduction_percent:.2f}",
                "static_tokens_per_second": row.static_tokens_per_second,
                "adaptive_tokens_per_second": row.adaptive_tokens_per_second,
                "throughput_delta_percent": f"{row.throughput_delta_percent:.2f}",
                "static_peak_live_bytes": row.static_peak_live_bytes,
                "adaptive_peak_live_bytes": row.adaptive_peak_live_bytes,
                "adaptive_fused_advantage_bytes": row.adaptive_fused_advantage_bytes,
                "adaptive_fused_advantage_ratio": f"{row.adaptive_fused_advantage_ratio:.4f}",
                "greedy_token_agreement": row.token_agreement,
                "final_policy": row.final_policy,
            })


def _markdown(rows: list[ExperimentSummary]) -> str:
    lines = [
        "# Adaptive KV Cache Experiment Summary",
        "",
        "| Experiment | Static KV (bytes) | Adaptive KV (bytes) | Reduction | Static tok/s | Adaptive tok/s | Throughput delta | Adaptive peak live (bytes) | Fused advantage (bytes) | Token agreement | Final policy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row.label} | {row.static_storage_bytes:,} | {row.adaptive_storage_bytes:,} | "
            f"{row.storage_reduction_percent:.2f}% | {row.static_tokens_per_second:.2f} | "
            f"{row.adaptive_tokens_per_second:.2f} | {row.throughput_delta_percent:+.2f}% | "
            f"{row.adaptive_peak_live_bytes:,} | {row.adaptive_fused_advantage_bytes:,} | "
            f"{row.token_agreement:.2%} | {row.final_policy} |"
        )
    return "\n".join(lines) + "\n"


def _interpretation(rows: list[ExperimentSummary]) -> str:
    """Write cautious, data-derived prose suitable for the results section."""
    lines = ["# Experimental Findings", ""]
    low = [row for row in rows if "pressure=low" in row.final_policy]
    constrained = [row for row in rows if "pressure=low" not in row.final_policy]
    if low:
        reductions = ", ".join(f"{row.storage_reduction_percent:.2f}%" for row in low)
        agreements = ", ".join(f"{row.token_agreement:.2%}" for row in low)
        lines += [
            "## Low-pressure behavior",
            "",
            f"For {len(low)} low-pressure run(s), adaptive allocation produced storage reductions of {reductions} and greedy-token agreement of {agreements}. This is expected: the adaptive policy preserves the offline high-precision allocation when memory pressure is low.",
            "",
        ]
    if constrained:
        average_reduction = sum(row.storage_reduction_percent for row in constrained) / len(constrained)
        average_delta = sum(row.throughput_delta_percent for row in constrained) / len(constrained)
        average_agreement = sum(row.token_agreement for row in constrained) / len(constrained)
        average_fused = sum(row.adaptive_fused_advantage_ratio for row in constrained) / len(constrained)
        lines += [
            "## Constrained-memory behavior",
            "",
            f"Across {len(constrained)} medium/high-pressure run(s), adaptive allocation reduced packed KV-cache storage by an average of {average_reduction:.2f}% relative to the static baseline. The measured throughput change was {average_delta:+.2f}%, while greedy-token agreement was {average_agreement:.2%}.",
            "",
            f"On the same runs, the reference backend's peak live-materialized K/V tensor was on average {average_fused:.2%} larger than what a fused kernel would have to allocate — that is the buffer a fused CUDA implementation would *not* have to materialize per decoding step. The numbers in the *Adaptive peak live (bytes)* and *Fused advantage (bytes)* columns are the actual measurement, not a derived ratio.",
            "",
            "The token-agreement value is an output-stability proxy, not task accuracy. A lower value means quantization changed the greedy decoding path; it does not by itself establish that the response is less correct. Report accuracy/perplexity on LongBench, GSM8K, or Wikitext-2 before making an accuracy claim.",
            "",
        ]
    lines += [
        "## Limitation of this reference benchmark",
        "",
        "The current cache is a correctness reference: packed K/V blocks are materialized before attention. The *Adaptive peak live (bytes)* column reports the size of that materialized buffer; the *Fused advantage (bytes)* column is the size a fused CUDA dequantization-attention kernel would *not* have to allocate. End-to-end GPU-memory savings and a production throughput number still require that kernel.",
    ]
    return "\n".join(lines) + "\n"


def _svg(rows: list[ExperimentSummary]) -> str:
    """Produce a dependency-free set of grouped bar charts."""
    width = max(1080, 180 * len(rows) + 180)
    height = 470
    labels = [html.escape(row.label) for row in rows]
    max_storage = max(max(row.static_storage_bytes, row.adaptive_storage_bytes) for row in rows)
    max_tps = max(max(row.static_tokens_per_second, row.adaptive_tokens_per_second) for row in rows)
    max_advantage = max(
        max(row.static_peak_live_bytes, row.adaptive_peak_live_bytes) for row in rows
    )
    chart = []
    panels = (
        (0, "KV-cache storage", lambda r: (r.static_storage_bytes, r.adaptive_storage_bytes), max_storage, "bytes"),
        (1, "Generation throughput", lambda r: (r.static_tokens_per_second, r.adaptive_tokens_per_second), max_tps, "tokens/s"),
        (2, "Peak live K/V (bytes)", lambda r: (r.static_peak_live_bytes, r.adaptive_peak_live_bytes), max_advantage, "bytes"),
    )
    panel_count = len(panels)
    panel_width = (width - 90) // panel_count
    for panel, title, getter, maximum, unit in panels:
        x0 = 70 + panel * panel_width
        baseline = 390
        top = 90
        chart.append(f'<text x="{x0}" y="40" font-size="18" font-family="Arial">{title}</text>')
        chart.append(f'<text x="{x0}" y="65" font-size="12" font-family="Arial">{unit}</text>')
        chart.append(f'<line x1="{x0}" y1="{baseline}" x2="{x0 + panel_width - 20}" y2="{baseline}" stroke="#444"/>')
        group_width = (panel_width - 30) / max(1, len(rows))
        for index, row in enumerate(rows):
            static, adaptive = getter(row)
            center = x0 + group_width * (index + 0.5)
            for offset, value, color in ((-18, static, "#2563eb"), (2, adaptive, "#f97316")):
                bar_height = 0 if maximum == 0 else (baseline - top) * value / maximum
                y = baseline - bar_height
                chart.append(f'<rect x="{center + offset:.1f}" y="{y:.1f}" width="16" height="{bar_height:.1f}" fill="{color}"/>')
            chart.append(f'<text x="{center:.1f}" y="410" text-anchor="middle" font-size="10" font-family="Arial">{labels[index][:18]}</text>')
    legend = '<rect x="70" y="435" width="12" height="12" fill="#2563eb"/><text x="88" y="446" font-size="12" font-family="Arial">Static</text><rect x="150" y="435" width="12" height="12" fill="#f97316"/><text x="168" y="446" font-size="12" font-family="Arial">Adaptive</text>'
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="Static and adaptive KV cache experiment comparison">' + "".join(chart) + legend + "</svg>"


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate experiment JSON reports into tables and SVG charts.")
    parser.add_argument("--inputs", required=True, help='Glob pattern, e.g. "results/*.json"')
    parser.add_argument("--output-dir", default="analysis")
    args = parser.parse_args()
    rows = load_reports(sorted(glob.glob(args.inputs)))
    output = Path(args.output_dir)
    write_assets(rows, output)
    print(f"Wrote {len(rows)} report(s) to {output}")


if __name__ == "__main__":
    main()
