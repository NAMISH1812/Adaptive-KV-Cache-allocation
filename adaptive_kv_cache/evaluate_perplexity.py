"""Token-by-token perplexity comparison for static and adaptive KV policies."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .benchmark import _load_profile
from .controller import AdaptiveKVController
from .static_controller import StaticKVController
from .transformers_adapter import make_adaptive_transformers_cache


@dataclass
class PerplexityResult:
    mode: str
    evaluated_tokens: int
    mean_negative_log_likelihood: float
    perplexity: float
    elapsed_seconds: float
    adaptive_kv_storage_bytes: int
    final_policy: str


def perplexity_from_nll(total_negative_log_likelihood: float, count: int) -> tuple[float, float]:
    if count <= 0:
        raise ValueError("at least one predicted token is required")
    mean = total_negative_log_likelihood / count
    return mean, math.exp(mean)


def _evaluate(model: Any, token_ids: Any, controller: Any, args: Any, mode: str) -> PerplexityResult:
    import torch
    import torch.nn.functional as functional

    cache = make_adaptive_transformers_cache(
        controller,
        recent_window=args.recent_window,
        cpu_memory_budget_bytes=args.cpu_memory_budget_mb * 1024 * 1024,
    )
    nll_total = 0.0
    start = time.perf_counter()
    current = token_ids[:, :1]
    with torch.inference_mode():
        for position in range(token_ids.shape[-1] - 1):
            output = model(input_ids=current, past_key_values=cache, use_cache=True)
            target = token_ids[:, position + 1]
            nll_total += functional.cross_entropy(output.logits[:, -1, :], target, reduction="sum").item()
            current = target.unsqueeze(-1)
    elapsed = time.perf_counter() - start
    mean_nll, perplexity = perplexity_from_nll(nll_total, token_ids.shape[-1] - 1)
    final_change = cache.adaptive_controller.current_change
    return PerplexityResult(
        mode=mode,
        evaluated_tokens=token_ids.shape[-1] - 1,
        mean_negative_log_likelihood=mean_nll,
        perplexity=perplexity,
        elapsed_seconds=elapsed,
        adaptive_kv_storage_bytes=cache.adaptive_storage_bytes,
        final_policy=final_change.current.reason if final_change else "not sampled",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare static and adaptive cache perplexity on local text.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--text-file", required=True, help="UTF-8 text used for evaluation")
    parser.add_argument("--profile", default="", help="JSON output from profile_model")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--recent-window", type=int, default=32)
    parser.add_argument("--cpu-memory-budget-mb", type=int, default=4096)
    parser.add_argument("--report", default="perplexity_report.json")
    args = parser.parse_args()
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Install `transformers` and `torch` before evaluating perplexity.") from exc
    text = Path(args.text_file).read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit("The evaluation text file is empty.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    token_ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_tokens).input_ids.to(device)
    if token_ids.shape[-1] < 2:
        raise SystemExit("The evaluation text must tokenize to at least two tokens.")
    layers = getattr(model.config, "num_hidden_layers", None)
    if not layers:
        raise SystemExit("Could not determine num_hidden_layers from this model configuration.")
    profile = _load_profile(args.profile, layers)
    static = _evaluate(model, token_ids, StaticKVController(profile), args, "static")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    adaptive = _evaluate(model, token_ids, AdaptiveKVController(profile), args, "adaptive")
    report = {
        "static": asdict(static),
        "adaptive": asdict(adaptive),
        "perplexity_delta_percent": 100 * (adaptive.perplexity / static.perplexity - 1),
    }
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
