"""CLI for deriving the offline layer profile used by adaptive allocation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .profiling import GradientLayerProfiler


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile K/V layer importance using calibration gradients.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True, help="UTF-8 text file: one calibration prompt per line")
    parser.add_argument("--output", default="layer_profile.json")
    parser.add_argument("--max-examples", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Install `transformers` and `torch` before profiling.") from exc
    prompt_path = Path(args.prompts)
    prompts = [line.strip() for line in prompt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    result = GradientLayerProfiler(model, tokenizer, max_length=args.max_length).profile(prompts, args.max_examples)
    payload = {"examples_used": result.examples_used, "importance": result.importance}
    Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
