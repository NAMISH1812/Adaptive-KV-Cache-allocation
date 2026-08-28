"""Dependency-free packing for unsigned 2-, 3-, and 4-bit integers."""

from __future__ import annotations


def pack_unsigned(values: list[int], bits: int) -> bytes:
    """Pack integer codes densely in little-endian bit order."""
    _validate_bits(bits)
    limit = 1 << bits
    if any(value < 0 or value >= limit for value in values):
        raise ValueError(f"values must lie in [0, {limit - 1}]")
    accumulator = 0
    available = 0
    result = bytearray()
    for value in values:
        accumulator |= value << available
        available += bits
        while available >= 8:
            result.append(accumulator & 0xFF)
            accumulator >>= 8
            available -= 8
    if available:
        result.append(accumulator)
    return bytes(result)


def unpack_unsigned(data: bytes, count: int, bits: int) -> list[int]:
    """Recover exactly ``count`` codes from :func:`pack_unsigned` output."""
    _validate_bits(bits)
    if count < 0:
        raise ValueError("count must be non-negative")
    accumulator = 0
    available = 0
    position = 0
    mask = (1 << bits) - 1
    result: list[int] = []
    while len(result) < count:
        while available < bits:
            if position >= len(data):
                raise ValueError("packed data ends before the requested number of values")
            accumulator |= data[position] << available
            position += 1
            available += 8
        result.append(accumulator & mask)
        accumulator >>= bits
        available -= bits
    return result


def _validate_bits(bits: int) -> None:
    if bits not in (2, 3, 4):
        raise ValueError("only 2-, 3-, and 4-bit packing is supported")
