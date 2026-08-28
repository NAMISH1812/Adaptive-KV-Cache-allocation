"""Build the deterministic ten-prompt benchmark JSONL."""

import argparse
import json
from pathlib import Path
from typing import List


def read_prompts(path: Path) -> List[str]:
    """Read non-empty calibration lines, preserving their order."""
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def build_records(prompts: List[str], count: int = 10) -> List[dict]:
    if len(prompts) < count:
        raise ValueError("calibration file must contain at least 10 prompts")
    return [{"id": "bench-%02d" % (index + 1), "prompt": prompt}
            for index, prompt in enumerate(prompts[:count])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("calibration_prompts.txt"),
                        help="one prompt per line (default: calibration_prompts.txt)")
    parser.add_argument("--out", type=Path, required=True,
                        help="output JSONL path")
    args = parser.parse_args()
    records = build_records(read_prompts(args.input))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()
