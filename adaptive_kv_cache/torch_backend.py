"""Optional PyTorch-backed quantized KV storage.

This is a correctness reference, not a replacement for a fused CUDA kernel.
It packs values densely, so its stored representation reflects the intended
memory saving. Dequantization happens only when a layer is requested.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .models import AllocationPlan
from .packing import pack_unsigned, unpack_unsigned

if TYPE_CHECKING:
    from .memory_measure import MemoryProbe


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for tensor quantization. Install it with "
            "`python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`."
        ) from exc
    return torch


@dataclass(frozen=True)
class PackedTensor:
    """Group-wise affine quantization metadata and densely packed codes."""

    shape: tuple[int, ...]
    bits: int
    group_size: int
    packed_codes: bytes
    scales: Any
    offsets: Any
    value_count: int
    original_dtype: Any
    source_device: Any

    @property
    def storage_bytes(self) -> int:
        # Metadata is stored as float32. It is deliberately included so memory
        # reports do not overstate savings for short cache entries.
        return len(self.packed_codes) + self.scales.numel() * 8


def quantize_tensor(tensor: Any, bits: int, group_size: int = 64) -> PackedTensor:
    """Quantize a floating tensor with per-group asymmetric affine scaling."""
    torch = _torch()
    if bits not in (2, 3, 4):
        raise ValueError("bits must be 2, 3, or 4")
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if not tensor.is_floating_point():
        raise TypeError("only floating-point tensors can be quantized")
    if tensor.numel() == 0:
        raise ValueError("empty tensors cannot be quantized")
    original_shape = tuple(tensor.shape)
    flat = tensor.detach().reshape(-1).to(device="cpu", dtype=torch.float32)
    count = flat.numel()
    padding = (-count) % group_size
    if padding:
        flat = torch.cat((flat, torch.zeros(padding, dtype=flat.dtype)))
    groups = flat.reshape(-1, group_size)
    offsets = groups.amin(dim=1)
    maxima = groups.amax(dim=1)
    scales = (maxima - offsets) / ((1 << bits) - 1)
    # Degenerate groups have one representable value; use scale 1 to avoid NaN.
    scales = torch.where(scales == 0, torch.ones_like(scales), scales)
    codes = torch.round((groups - offsets[:, None]) / scales[:, None]).clamp_(0, (1 << bits) - 1).to(torch.int32)
    return PackedTensor(
        shape=original_shape,
        bits=bits,
        group_size=group_size,
        packed_codes=pack_unsigned(codes.flatten().tolist(), bits),
        scales=scales,
        offsets=offsets,
        value_count=count,
        original_dtype=tensor.dtype,
        source_device=tensor.device,
    )


def dequantize_tensor(packed: PackedTensor, device: Any | None = None) -> Any:
    """Restore a tensor approximately, on CPU or the requested PyTorch device."""
    torch = _torch()
    total = packed.scales.numel() * packed.group_size
    codes = torch.tensor(unpack_unsigned(packed.packed_codes, total, packed.bits), dtype=torch.float32)
    values = codes.reshape(-1, packed.group_size) * packed.scales[:, None] + packed.offsets[:, None]
    values = values.flatten()[: packed.value_count].reshape(packed.shape).to(dtype=packed.original_dtype)
    return values.to(device=device if device is not None else packed.source_device)


@dataclass
class _CacheEntry:
    key: Any
    value: Any
    quantized: bool


class AdaptiveKVCache:
    """Stores token KV blocks using the allocation plan in effect at append time.

    The final ``recent_window`` entries per layer remain full precision. Older
    entries are compressed with the bit-width for their layer. Existing packed
    entries are never implicitly rewritten when the plan changes.
    """

    def __init__(
        self,
        recent_window: int = 32,
        group_size: int = 64,
        probe: "MemoryProbe | None" = None,
    ) -> None:
        if recent_window < 0:
            raise ValueError("recent_window must be non-negative")
        self.recent_window = recent_window
        self.group_size = group_size
        self.probe = probe
        self._entries: dict[int, list[_CacheEntry]] = {}

    def append(self, layer: int, key: Any, value: Any, plan: AllocationPlan) -> None:
        if layer not in plan.layer_bits:
            raise KeyError(f"layer {layer} is not present in the allocation plan")
        if key.shape != value.shape:
            raise ValueError("key and value tensors must have identical shapes")
        # Models prefill a prompt with multiple token positions at once, while
        # decoding usually writes one position. Splitting on the sequence axis
        # gives ``recent_window`` its documented token, rather than call, units.
        for position in range(key.shape[-2]):
            self._append_token(layer, key[..., position : position + 1, :], value[..., position : position + 1, :], plan)

    def _append_token(self, layer: int, key: Any, value: Any, plan: AllocationPlan) -> None:
        entries = self._entries.setdefault(layer, [])
        entries.append(_CacheEntry(key=key.detach(), value=value.detach(), quantized=False))
        cutoff = len(entries) - self.recent_window - 1
        if cutoff >= 0 and not entries[cutoff].quantized:
            old = entries[cutoff]
            bits = plan.layer_bits[layer]
            entries[cutoff] = _CacheEntry(
                key=quantize_tensor(old.key, bits, self.group_size),
                value=quantize_tensor(old.value, bits, self.group_size),
                quantized=True,
            )
        if self.probe is not None:
            self.probe.record_append(self)

    def materialize(self, layer: int, device: Any | None = None) -> tuple[Any, Any]:
        """Return all cached token blocks for ``layer`` concatenated on axis -2."""
        torch = _torch()
        entries = self._entries.get(layer, [])
        if not entries:
            raise KeyError(f"no KV entries stored for layer {layer}")
        if device is None:
            latest = entries[-1].key
            device = latest.source_device if entries[-1].quantized else latest.device
        keys = [dequantize_tensor(item.key, device) if item.quantized else item.key.to(device=device) for item in entries]
        values = [dequantize_tensor(item.value, device) if item.quantized else item.value.to(device=device) for item in entries]
        materialized_keys = torch.cat(keys, dim=-2)
        materialized_values = torch.cat(values, dim=-2)
        if self.probe is not None:
            self.probe.record_materialize(materialized_keys, materialized_values)
        return materialized_keys, materialized_values

    def estimated_storage_bytes(self) -> int:
        total = 0
        for entries in self._entries.values():
            for entry in entries:
                if entry.quantized:
                    total += entry.key.storage_bytes + entry.value.storage_bytes
                else:
                    total += entry.key.numel() * entry.key.element_size()
                    total += entry.value.numel() * entry.value.element_size()
        return total
