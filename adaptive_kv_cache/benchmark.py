"""Greedy-generation benchmark for the adaptive Transformers cache."""

from __future__ import annotations

import argparse
import json
import time

from .controller import AdaptiveKVController
from .models import LayerProfile
from .transformers_adapter import make_adaptive_transformers_cache


def main() -> None:
    parser = argparse.ArgumentParser(description="Run adaptive KV-cache generation with a Hugging Face causal LLM.")
    parser.add_argument("--model", required=True, help="Hugging Face model id or local model directory")
    parser.add_argument("--prompt", default="Explain KV cache quantization in one paragraph.")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--recent-window", type=int, default=32)
    parser.add_argument("--cpu-memory-budget-mb", type=int, default=4096)
    parser.add_argument("--profile", default="", help="JSON output from profile_model; defaults to a temporary descending prior")
    args = parser.parse_args()

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Install `transformers` and `torch` before running this benchmark.") from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    layers = getattr(model.config, "num_hidden_layers", None)
    if not layers:
        raise SystemExit("Could not determine num_hidden_layers from this model configuration.")
    profile = _load_profile(args.profile, layers)
    cache = make_adaptive_transformers_cache(
        AdaptiveKVController(profile),
        recent_window=args.recent_window,
        cpu_memory_budget_bytes=args.cpu_memory_budget_mb * 1024 * 1024,
    )
    encoded = tokenizer(args.prompt, return_tensors="pt").to(device)
    start = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            past_key_values=cache,
        )
    elapsed = time.perf_counter() - start
    new_tokens = generated.shape[-1] - encoded.input_ids.shape[-1]
    print(tokenizer.decode(generated[0], skip_special_tokens=True))
    print(f"new_tokens={new_tokens} elapsed_s={elapsed:.3f} tokens_per_s={new_tokens / elapsed:.2f}")
    print(f"adaptive_kv_storage_bytes={cache.adaptive_storage_bytes}")
    if cache.adaptive_controller.current_change:
        print(cache.adaptive_controller.current_change.current.reason)


def _load_profile(path: str, layers: int) -> LayerProfile:
    if not path:
        return LayerProfile({index: float(layers - index) for index in range(layers)})
    with open(path, encoding="utf-8") as stream:
        data = json.load(stream)
    scores = data.get("importance", data)
    profile = LayerProfile({int(layer): float(score) for layer, score in scores.items()})
    if set(profile.importance) != set(range(layers)):
        raise ValueError("Profile layer indices must exactly match the loaded model")
    return profile


if __name__ == "__main__":
    main()
