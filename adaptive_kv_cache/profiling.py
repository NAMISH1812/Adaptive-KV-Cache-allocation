"""Offline gradient-based K/V layer-importance profiling."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

from .models import LayerProfile


_KV_PROJECTION = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:self_attn\.)?([kv]_proj)\.weight$")


@dataclass(frozen=True)
class ProfilingResult:
    importance: dict[int, float]
    examples_used: int

    def to_layer_profile(self) -> LayerProfile:
        return LayerProfile(self.importance)


class GradientLayerProfiler:
    """Ranks layers by mean L2 gradient norm of K/V projection weights.

    This implements KVmix's offline sensitivity idea. The score is useful as a
    relative ranking, so it is averaged across calibration examples rather than
    compared across different models.
    """

    def __init__(self, model: Any, tokenizer: Any, max_length: int = 512) -> None:
        if max_length < 2:
            raise ValueError("max_length must be at least 2")
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self._parameters = self._find_kv_projection_parameters()
        if not self._parameters:
            raise ValueError("No K/V projection weights found. Expected names containing layers.<n>.self_attn.k_proj/v_proj.weight")

    def profile(self, prompts: Iterable[str], max_examples: int | None = None) -> ProfilingResult:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for gradient profiling") from exc
        device = next(self.model.parameters()).device
        original_training = self.model.training
        self.model.train()  # Ensures gradients are enabled for the loss path.
        totals: dict[int, float] = defaultdict(float)
        examples = 0
        try:
            for prompt in prompts:
                if max_examples is not None and examples >= max_examples:
                    break
                encoded = self.tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.max_length,
                )
                if encoded.input_ids.shape[-1] < 2:
                    continue
                encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
                labels = encoded["input_ids"].clone()
                self.model.zero_grad(set_to_none=True)
                output = self.model(**encoded, labels=labels, use_cache=False)
                output.loss.backward()
                for layer, parameter in self._parameters:
                    if parameter.grad is not None:
                        totals[layer] += parameter.grad.detach().float().norm(p=2).item()
                examples += 1
        finally:
            self.model.zero_grad(set_to_none=True)
            self.model.train(original_training)
        if examples == 0:
            raise ValueError("No calibration prompt contained at least two tokens")
        layers = sorted({layer for layer, _ in self._parameters})
        return ProfilingResult({layer: totals[layer] / examples for layer in layers}, examples)

    def _find_kv_projection_parameters(self) -> list[tuple[int, Any]]:
        found: list[tuple[int, Any]] = []
        for name, parameter in self.model.named_parameters():
            match = _KV_PROJECTION.search(name)
            if match:
                found.append((int(match.group(1)), parameter))
        return found
