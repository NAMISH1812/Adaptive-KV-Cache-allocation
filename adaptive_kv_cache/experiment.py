"""Compare static and runtime-adaptive KV allocation on identical decoding."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from typing import Any

from .controller import AdaptiveKVController
from .memory_measure import MemoryProbe, measure_run
from .models import LayerProfile
from .benchmark import _load_profile
from .static_controller import StaticKVController
from .transformers_adapter import make_adaptive_transformers_cache


@dataclass
class ExperimentResult:
    mode: str
    new_tokens: int
    elapsed_seconds: float
    tokens_per_second: float
    adaptive_kv_storage_bytes: int
    peak_live_materialized_bytes: int
    fused_advantage_bytes: int
    fused_advantage_ratio: float
    final_policy: str
    generated_token_ids: list[int]


def _run(model: Any, inputs: Any, controller: Any, args: Any, mode: str) -> ExperimentResult:
    import torch

    probe = MemoryProbe()
    cache = make_adaptive_transformers_cache(
        controller,
        recent_window=args.recent_window,
        cpu_memory_budget_bytes=args.cpu_memory_budget_mb * 1024 * 1024,
        probe=probe,
    )
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            past_key_values=cache,
        )
    elapsed = time.perf_counter() - start
    prompt_tokens = inputs.input_ids.shape[-1]
    continuation = output[0, prompt_tokens:].tolist()
    final_change = cache.adaptive_controller.current_change
    final_sequence_length = prompt_tokens + len(continuation)
    run = measure_run(cache, probe, mode, final_sequence_length)
    return ExperimentResult(
        mode=mode,
        new_tokens=len(continuation),
        elapsed_seconds=round(elapsed, 4),
        tokens_per_second=round(len(continuation) / elapsed, 4),
        adaptive_kv_storage_bytes=cache.adaptive_storage_bytes,
        peak_live_materialized_bytes=run.peak_live_materialized_bytes,
        fused_advantage_bytes=run.fused_advantage_bytes,
        fused_advantage_ratio=run.fused_advantage_ratio,
        final_policy=final_change.current.reason if final_change else "not sampled",
        generated_token_ids=continuation,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare static and adaptive KV-cache allocation.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="Explain KV cache quantization in one paragraph.")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--recent-window", type=int, default=32)
    parser.add_argument("--cpu-memory-budget-mb", type=int, default=4096)
    parser.add_argument("--report", default="", help="Optional path for a JSON experiment report")
    parser.add_argument("--profile", default="", help="JSON output from profile_model")
    args = parser.parse_args()
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Install `transformers` and `torch` before running this experiment.") from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    inputs = tokenizer(args.prompt, return_tensors="pt").to(device)
    layer_count = getattr(model.config, "num_hidden_layers", None)
    if not layer_count:
        raise SystemExit("Could not determine num_hidden_layers from this model configuration.")
    profile = _load_profile(args.profile, layer_count)
    static = _run(model, inputs, StaticKVController(profile), args, "static")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    adaptive = _run(model, inputs, AdaptiveKVController(profile), args, "adaptive")
    overlap = sum(a == b for a, b in zip(static.generated_token_ids, adaptive.generated_token_ids))
    report = {
        "static": asdict(static),
        "adaptive": asdict(adaptive),
        "greedy_token_agreement": round(overlap / max(1, min(static.new_tokens, adaptive.new_tokens)), 4),
        "storage_reduction_vs_static_percent": round(
            100 * (1 - adaptive.adaptive_kv_storage_bytes / max(1, static.adaptive_kv_storage_bytes)), 2
        ),
    }
    print(json.dumps(report, indent=2))
    if args.report:
        with open(args.report, "w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
