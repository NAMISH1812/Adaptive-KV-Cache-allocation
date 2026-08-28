"""Generate comparison plots from a simulation results JSON.

Usage::

    python -m scripts.plot_results --in results/sim_results.json \
        --out report/figures/

Produces four PNGs:

    * ``hit_rate.png``     – prefix-cache hit rate per allocator/workload
    * ``throughput.png``   – completed tokens/sec per allocator/workload
    * ``ttft.png``         – mean TTFT per allocator/workload
    * ``fairness.png``     – Jain's fairness index per allocator/workload
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np

ALLOCATOR_ORDER = [
    "unified_static",
    "prefix_sharing",
    "static_budget",
    "adaptive_lru",
]
ALLOCATOR_LABELS = {
    "unified_static": "Unified Static",
    "prefix_sharing": "Prefix Sharing",
    "static_budget": "Static Budget",
    "adaptive_lru": "Adaptive LRU (ours)",
}
COLOURS = {
    "unified_static": "#9ca3af",
    "prefix_sharing": "#60a5fa",
    "static_budget": "#fbbf24",
    "adaptive_lru": "#10b981",
}


def _group_by_workload(rows: List[dict]) -> Dict[str, List[dict]]:
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        grouped[r["workload"]].append(r)
    return grouped


def _bar_plot(
    rows: List[dict],
    metric: str,
    title: str,
    ylabel: str,
    out_path: str,
    fmt: str = "{:.2f}",
) -> None:
    grouped = _group_by_workload(rows)
    workloads = list(grouped.keys())
    n_w = len(workloads)
    n_a = len(ALLOCATOR_ORDER)

    x = np.arange(n_w)
    width = 0.8 / n_a

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, aname in enumerate(ALLOCATOR_ORDER):
        vals = []
        for w in workloads:
            match = next(
                (r for r in grouped[w] if r["allocator"] == aname), None
            )
            vals.append(match[metric] if match else 0.0)
        ax.bar(
            x + (i - (n_a - 1) / 2) * width,
            vals,
            width,
            label=ALLOCATOR_LABELS[aname],
            color=COLOURS[aname],
        )

    ax.set_xticks(x)
    ax.set_xticklabels([w.replace("_", " ").title() for w in workloads])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=9)

    # Per-bar value labels
    for i, aname in enumerate(ALLOCATOR_ORDER):
        for j, w in enumerate(workloads):
            match = next(
                (r for r in grouped[w] if r["allocator"] == aname), None
            )
            if match is None:
                continue
            ax.text(
                x[j] + (i - (n_a - 1) / 2) * width,
                match[metric],
                fmt.format(match[metric]),
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=0,
            )

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"wrote {out_path}")


def plot_all(rows: List[dict], out_dir: str) -> None:
    _bar_plot(
        rows, "hit_rate", "Prefix-cache hit rate",
        "Hit rate", os.path.join(out_dir, "hit_rate.png"),
        fmt="{:.1%}",
    )
    _bar_plot(
        rows, "throughput", "Throughput",
        "Tokens / sec", os.path.join(out_dir, "throughput.png"),
        fmt="{:.0f}",
    )
    _bar_plot(
        rows, "mean_ttft", "Mean time-to-first-token",
        "Seconds", os.path.join(out_dir, "ttft.png"),
        fmt="{:.3f}",
    )
    _bar_plot(
        rows, "jains_fairness", "Jain's fairness index",
        "Fairness (1.0 = perfectly fair)",
        os.path.join(out_dir, "fairness.png"),
        fmt="{:.3f}",
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in", dest="in_path", default="results/sim_results.json")
    p.add_argument("--out", dest="out_dir", default="report/figures")
    args = p.parse_args()
    with open(args.in_path) as f:
        rows = json.load(f)
    plot_all(rows, args.out_dir)


if __name__ == "__main__":
    main()
