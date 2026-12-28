"""Plasma bounded LRU cache for decoded CPU expert matrices.

This is host-memory caching only; no GPU allocations are performed.
"""
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
import hmac
from math import isfinite
from pathlib import Path
from struct import unpack
from .streamed import ExpertSpans
from .cpu_reference import feedforward


@dataclass(frozen=True)
class CachedExpert:
    gate: tuple[tuple[float, ...], ...]
    up: tuple[tuple[float, ...], ...]
    down: tuple[tuple[float, ...], ...]
    accounted_bytes: int


def decode_expert(path: str | Path, spans: ExpertSpans,
                  expected_digest: str | None = None) -> CachedExpert:
    """Read three validated, non-overlapping FP32 matrix ranges."""
    items = (spans.gate, spans.up, spans.down)
    if any(s.offset < 0 or s.rows <= 0 or s.cols <= 0 for s in items):
        raise ValueError("invalid span")
    intervals = sorted((s.offset, s.offset + s.size) for s in items)
    if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
        raise ValueError("overlapping spans")
    if spans.gate.rows != spans.up.rows or spans.down.cols != spans.gate.rows:
        raise ValueError("hidden dimension mismatch")
    if spans.gate.cols != spans.up.cols:
        raise ValueError("input dimension mismatch")
    if spans.down.rows != spans.gate.cols:
        raise ValueError("output dimension mismatch")
    matrices = []
    digest = sha256() if expected_digest is not None else None
    with open(path, "rb") as f:
        for s in items:
            f.seek(s.offset)
            raw = f.read(s.size)
            if len(raw) != s.size:
                raise EOFError("incomplete matrix")
            if digest is not None:
                digest.update(raw)
            values = unpack("<" + str(s.rows * s.cols) + "f", raw)
            if any(not isfinite(v) for v in values):
                raise ValueError("nonfinite weight")
            matrices.append(tuple(tuple(values[i*s.cols:(i+1)*s.cols])
                                  for i in range(s.rows)))
    if digest is not None and not hmac.compare_digest(
            digest.hexdigest(), expected_digest):
        raise RuntimeError("expert source changed during cache load")
    return CachedExpert(*matrices, sum(s.size for s in items))


class ExpertCache:
    """LRU with a logical decoded-FP32 payload budget.

    The byte budget accounts for numerical payload sizes, not Python object
    overhead. Therefore it is not a hard process-memory limit.
    """
    def __init__(self, capacity_bytes: int):
        if capacity_bytes < 0:
            raise ValueError("negative cache capacity")
        self.capacity_bytes = capacity_bytes
        self._items: OrderedDict[str, CachedExpert] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @property
    def used_bytes(self) -> int:
        return sum(item.accounted_bytes for item in self._items.values())

    def clear(self) -> None:
        self._items.clear()

    def get(self, key: str, path: str | Path, spans: ExpertSpans,
            *, expected_digest: str | None = None) -> CachedExpert:
        if not key:
            raise ValueError("empty expert key")
        if key in self._items:
            self.hits += 1
            self._items.move_to_end(key)
            return self._items[key]
        self.misses += 1
        value = decode_expert(path, spans, expected_digest=expected_digest)
        if value.accounted_bytes <= self.capacity_bytes:
            while self.used_bytes + value.accounted_bytes > self.capacity_bytes:
                self._items.popitem(last=False)
                self.evictions += 1
            self._items[key] = value
        return value

    def execute(self, key: str, path: str | Path, spans: ExpertSpans,
                x: list[float]) -> list[float]:
        value = self.get(key, path, spans)
        return feedforward(x, value.gate, value.up, value.down)
