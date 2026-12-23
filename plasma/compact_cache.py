"""Compact immutable FP32 expert cache with exact payload-byte accounting.

The byte budget covers stored weight payloads, not interpreter overhead,
temporary decoding, file buffers or model activations.
"""
from collections import OrderedDict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from struct import unpack_from
from .streamed import ExpertSpans
from .cpu_reference import silu


@dataclass(frozen=True)
class CompactExpert:
    payload: bytes
    spans: ExpertSpans

    @property
    def nbytes(self) -> int:
        return len(self.payload)

    def _matvec(self, span, x):
        if len(x) != span.cols:
            raise ValueError("matrix-vector shape mismatch")
        return [sum(unpack_from("<f", self.payload, span.offset + 4*(r*span.cols+c))[0] * x[c]
                    for c in range(span.cols)) for r in range(span.rows)]

    def execute(self, x: list[float]) -> list[float]:
        if not x or any(not isfinite(v) for v in x):
            raise ValueError("invalid input")
        gate = self._matvec(self.spans.gate, x)
        up = self._matvec(self.spans.up, x)
        hidden = [silu(a)*b for a,b in zip(gate, up)]
        return self._matvec(self.spans.down, hidden)


def load_compact(path: str | Path, spans: ExpertSpans) -> CompactExpert:
    """Load exact contiguous raw FP32 spans, rebasing offsets into one buffer."""
    matrices = (spans.gate, spans.up, spans.down)
    if any(s.offset < 0 or s.rows <= 0 or s.cols <= 0 for s in matrices):
        raise ValueError("invalid matrix span")
    if spans.gate.cols != spans.up.cols or spans.gate.rows != spans.up.rows or spans.down.cols != spans.gate.rows or spans.down.rows != spans.gate.cols:
        raise ValueError("invalid expert dimensions")
    ranges = sorted((s.offset, s.offset+s.size) for s in matrices)
    if any(a[1] > b[0] for a,b in zip(ranges, ranges[1:])):
        raise ValueError("overlapping matrix spans")
    from .streamed import ExpertSpans as ES, MatrixSpan as MS
    chunks = []
    rebased = []
    offset = 0
    with open(path, "rb") as f:
        for span in matrices:
            f.seek(span.offset)
            raw = f.read(span.size)
            if len(raw) != span.size:
                raise EOFError("short expert weight read")
            for pos in range(0, len(raw), 4):
                if not isfinite(unpack_from("<f", raw, pos)[0]):
                    raise ValueError("nonfinite weight")
            chunks.append(raw)
            rebased.append(MS(offset, span.rows, span.cols))
            offset += len(raw)
    return CompactExpert(b"".join(chunks), ES(*rebased))


class CompactCache:
    def __init__(self, capacity_bytes: int):
        if capacity_bytes < 0:
            raise ValueError("negative capacity")
        self.capacity_bytes = capacity_bytes
        self._items: OrderedDict[str, CompactExpert] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @property
    def used_bytes(self) -> int:
        return sum(x.nbytes for x in self._items.values())

    def get(self, identity: str, path: str | Path, spans: ExpertSpans) -> CompactExpert:
        """Identity MUST represent immutable content and matrix layout."""
        if not identity:
            raise ValueError("empty content identity")
        if identity in self._items:
            self.hits += 1
            self._items.move_to_end(identity)
            return self._items[identity]
        self.misses += 1
        value = load_compact(path, spans)
        if value.nbytes <= self.capacity_bytes:
            while self.used_bytes + value.nbytes > self.capacity_bytes:
                self._items.popitem(last=False)
                self.evictions += 1
            self._items[identity] = value
        return value

    def lookup(self, identity: str) -> CompactExpert | None:
        """Return a cached immutable payload without reading the backing file."""
        if not identity:
            raise ValueError("empty content identity")
        item = self._items.get(identity)
        if item is not None:
            self.hits += 1
            self._items.move_to_end(identity)
        return item
