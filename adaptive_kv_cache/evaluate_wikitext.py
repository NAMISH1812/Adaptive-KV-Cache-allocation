"""Wikitext-2 perplexity evaluation for static and adaptive KV-cache policies.

This module reuses the token-by-token perplexity computation from
:mod:`adaptive_kv_cache.evaluate_perplexity` but reports mean and standard
deviation across multiple non-overlapping chunks of the test set, mirroring
how Wikitext-2 PPL is typically reported in the quantization literature. The
per-chunk PPL plus the aggregate PPL across all evaluated tokens give a
reproducible quality number for the static-vs-adaptive comparison.

The script reads a UTF-8 text file (one document per blank line, exactly the
shape of ``wikitext-2-raw-v1``) and tokenizes the joined text with the model
tokenizer. It then evaluates the configured number of chunks at the configured
chunk size, in tokens, and writes a JSON report with both the per-chunk and
aggregate numbers.
"""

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
from .memory_measure import MemoryProbe, measure_run
from .static_controller import StaticKVController
from .transformers_adapter import make_adaptive_transformers_cache


@dataclass
class ChunkResult:
    chunk_index: int
    evaluated_tokens: int
    mean_negative_log_likelihood: float
    perplexity: float
    final_policy: str


@dataclass
class PolicyResult:
    mode: str
    evaluated_tokens: int
    mean_negative_log_likelihood: float
    perplexity: float
    chunk_perplexities: list[float]
    final_policy: str
    elapsed_seconds: float
    adaptive_kv_storage_bytes: int
    peak_live_materialized_bytes: int
    fused_advantage_bytes: int
    fused_advantage_ratio: float


def perplexity_from_nll(total_negative_log_likelihood: float, count: int) -> tuple[float, float]:
    if count <= 0:
        raise ValueError("at least one predicted token is required")
    mean = total_negative_log_likelihood / count
    return mean, math.exp(mean)


def _evaluate_chunk(
    model: Any,
    token_ids: Any,
    controller: Any,
    *,
    mode: str,
    recent_window: int,
    cpu_memory_budget_bytes: int,
    chunk_index: int,
) -> tuple[ChunkResult, MemoryProbe]:
    import torch
    import torch.nn.functional as functional

    probe = MemoryProbe()
    cache = make_adaptive_transformers_cache(
        controller,
        recent_window=recent_window,
        cpu_memory_budget_bytes=cpu_memory_budget_bytes,
        probe=probe,
    )
    nll_total = 0.0
    current = token_ids[:, :1]
    with torch.inference_mode():
        for position in range(token_ids.shape[-1] - 1):
            output = model(input_ids=current, past_key_values=cache, use_cache=True)
            target = token_ids[:, position + 1]
            nll_total += functional.cross_entropy(output.logits[:, -1, :], target, reduction="sum").item()
            current = target.unsqueeze(-1)
    mean_nll, perplexity = perplexity_from_nll(nll_total, token_ids.shape[-1] - 1)
    final_change = cache.adaptive_controller.current_change
    return (
        ChunkResult(
            chunk_index=chunk_index,
            evaluated_tokens=token_ids.shape[-1] - 1,
            mean_negative_log_likelihood=mean_nll,
            perplexity=perplexity,
            final_policy=final_change.current.reason if final_change else "not sampled",
        ),
        probe,
    )


def _evaluate_full(
    model: Any,
    token_ids: Any,
    controller: Any,
    *,
    mode: str,
    recent_window: int,
    cpu_memory_budget_bytes: int,
    chunk_size: int,
) -> PolicyResult:
    total_tokens = token_ids.shape[-1]
    nll_total = 0.0
    evaluated_tokens = 0
    chunk_count = 0
    chunk_perplexities: list[float] = []
    final_policy = "not sampled"
    last_probe = MemoryProbe()
    start = time.perf_counter()
    for start_idx in range(0, total_tokens, chunk_size):
        end_idx = min(total_tokens, start_idx + chunk_size + 1)
        chunk_token_count = end_idx - start_idx - 1
        if chunk_token_count < 1:
            continue
        chunk = token_ids[:, start_idx:end_idx]
        result, last_probe = _evaluate_chunk(
            model,
            chunk,
            controller,
            mode=mode,
            recent_window=recent_window,
            cpu_memory_budget_bytes=cpu_memory_budget_bytes,
            chunk_index=chunk_count,
        )
        nll_total += result.mean_negative_log_likelihood * result.evaluated_tokens
        evaluated_tokens += result.evaluated_tokens
        chunk_perplexities.append(result.perplexity)
        final_policy = result.final_policy
        chunk_count += 1
    elapsed = time.perf_counter() - start
    if evaluated_tokens <= 0:
        raise ValueError("No tokens were evaluated")
    mean_nll, perplexity = perplexity_from_nll(nll_total, evaluated_tokens)
    run = measure_run(
        cache=_CacheForStorage(last_probe.peak_stored_bytes),
        probe=last_probe,
        mode=mode,
        final_sequence_length=total_tokens,
    )
    return PolicyResult(
        mode=mode,
        evaluated_tokens=evaluated_tokens,
        mean_negative_log_likelihood=mean_nll,
        perplexity=perplexity,
        chunk_perplexities=chunk_perplexities,
        final_policy=final_policy,
        elapsed_seconds=elapsed,
        adaptive_kv_storage_bytes=run.peak_stored_bytes,
        peak_live_materialized_bytes=run.peak_live_materialized_bytes,
        fused_advantage_bytes=run.fused_advantage_bytes,
        fused_advantage_ratio=run.fused_advantage_ratio,
    )


class _CacheForStorage:
    """Tiny stand-in for AdaptiveKVCache used by :func:`measure_run`.

    ``measure_run`` calls ``estimated_storage_bytes()`` on the cache to fill
    ``final_storage_bytes``. For a multi-chunk run we only need a static
    number from the last probe, not a live backend, so this avoids a circular
    import between the evaluation module and the backend.
    """

    def __init__(self, stored_bytes: int) -> None:
        self._stored_bytes = stored_bytes

    def estimated_storage_bytes(self) -> int:
        return self._stored_bytes


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate static vs. adaptive policies on Wikitext-2 (or any joined UTF-8 text).")
    parser.add_argument("--model", required=True)
    parser.add_argument("--text-file", required=True, help="UTF-8 text file. Documents are separated by blank lines.")
    parser.add_argument("--profile", default="", help="JSON output from profile_model")
    parser.add_argument("--max-tokens", type=int, default=8192, help="Maximum number of tokens to evaluate")
    parser.add_argument("--chunk-size", type=int, default=512, help="Per-chunk token count (Wikitext-2 PPL is reported at the chunk level)")
    parser.add_argument("--recent-window", type=int, default=32)
    parser.add_argument("--cpu-memory-budget-mb", type=int, default=4096)
    parser.add_argument("--report", default="wikitext2_report.json")
    args = parser.parse_args()
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Install `transformers` and `torch` before running this evaluation.") from exc
    text = Path(args.text_file).read_text(encoding="utf-8")
    if not text.strip():
        raise SystemExit("The evaluation text file is empty.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    token_ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_tokens + 1).input_ids.to(device)
    if token_ids.shape[-1] < 2:
        raise SystemExit("The evaluation text must tokenize to at least two tokens.")
    layers = getattr(model.config, "num_hidden_layers", None)
    if not layers:
        raise SystemExit("Could not determine num_hidden_layers from this model configuration.")
    profile = _load_profile(args.profile, layers)
    static = _evaluate_full(
        model,
        token_ids,
        StaticKVController(profile),
        mode="static",
        recent_window=args.recent_window,
        cpu_memory_budget_bytes=args.cpu_memory_budget_mb * 1024 * 1024,
        chunk_size=args.chunk_size,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    adaptive = _evaluate_full(
        model,
        token_ids,
        AdaptiveKVController(profile),
        mode="adaptive",
        recent_window=args.recent_window,
        cpu_memory_budget_bytes=args.cpu_memory_budget_mb * 1024 * 1024,
        chunk_size=args.chunk_size,
    )
    chunk_mean = sum(adaptive.chunk_perplexities) / max(1, len(adaptive.chunk_perplexities))
    chunk_var = sum((p - chunk_mean) ** 2 for p in adaptive.chunk_perplexities) / max(1, len(adaptive.chunk_perplexities))
    chunk_std = math.sqrt(chunk_var)
    report = {
        "model": args.model,
        "text_file": args.text_file,
        "max_tokens": args.max_tokens,
        "chunk_size": args.chunk_size,
        "chunks_evaluated": len(adaptive.chunk_perplexities),
        "static": asdict(static),
        "adaptive": asdict(adaptive),
        "perplexity_delta_percent": 100 * (adaptive.perplexity / static.perplexity - 1),
        "adaptive_chunk_ppl_mean": chunk_mean,
        "adaptive_chunk_ppl_std": chunk_std,
    }
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
