"""Run a reproducible grid of static-versus-adaptive cache experiments."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


def _parse_ints(raw: str, name: str) -> list[int]:
    try:
        values = [int(value.strip()) for value in raw.split(",") if value.strip()]
    except ValueError as exc:
        raise ValueError(f"{name} must be comma-separated integers") from exc
    if not values or any(value <= 0 for value in values):
        raise ValueError(f"{name} must contain positive integers")
    return values


def _parse_floats(raw: str, name: str) -> list[float]:
    try:
        values = [float(value.strip()) for value in raw.split(",") if value.strip()]
    except ValueError as exc:
        raise ValueError(f"{name} must be comma-separated numbers") from exc
    if not values or any(value <= 0 for value in values):
        raise ValueError(f"{name} must contain positive numbers")
    return values


def _safe_label(text: str) -> str:
    label = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return label[:40] or "prompt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a prompt/length/budget experiment grid.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True, help="UTF-8 text file: one prompt per line")
    parser.add_argument("--profile", default="")
    parser.add_argument("--budgets-mb", default="4096,1", help="Comma-separated CPU cache budgets")
    parser.add_argument("--lengths", default="64,128", help="Comma-separated max_new_tokens values")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--max-prompts", type=int, default=2)
    args = parser.parse_args()
    budgets = _parse_floats(args.budgets_mb, "budgets-mb")
    lengths = _parse_ints(args.lengths, "lengths")
    prompts = [line.strip() for line in Path(args.prompts).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not prompts:
        raise SystemExit("No prompts were found")
    if args.max_prompts <= 0:
        raise SystemExit("max-prompts must be positive")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = prompts[: args.max_prompts]
    total = len(selected) * len(budgets) * len(lengths)
    completed = 0
    for prompt_index, prompt in enumerate(selected, start=1):
        for budget in budgets:
            for length in lengths:
                filename = f"p{prompt_index}-{_safe_label(prompt)}-b{budget}mb-n{length}.json"
                report_path = output_dir / filename
                command = [
                    sys.executable, "-m", "adaptive_kv_cache.experiment",
                    "--model", args.model,
                    "--prompt", prompt,
                    "--max-new-tokens", str(length),
                    "--cpu-memory-budget-mb", str(budget),
                    "--report", str(report_path),
                ]
                if args.profile:
                    command.extend(("--profile", args.profile))
                completed += 1
                print(f"[{completed}/{total}] {report_path}", flush=True)
                subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
