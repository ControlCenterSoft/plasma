"""Plasma CPU reference: execute a file-backed FP32 expert on demand."""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from struct import unpack
from .cpu_reference import feedforward
from .storage import Block, StorageLoader

@dataclass(frozen=True)
class MatrixSpan:
    offset: int
    rows: int
    cols: int

    @property
    def size(self) -> int:
        return self.rows * self.cols * 4

@dataclass(frozen=True)
class ExpertSpans:
    gate: MatrixSpan
    up: MatrixSpan
    down: MatrixSpan

def execute_expert(path: str | Path, spans: ExpertSpans, x: list[float],
                   max_inflight_bytes: int = 8 * 1024 * 1024) -> list[float]:
    """Load one expert's matrices and execute CPU SwiGLU, without GPU allocation."""
    if not x or any(not isfinite(v) for v in x):
        raise ValueError("invalid input vector")
    if spans.gate.cols != len(x) or spans.up.cols != len(x):
        raise ValueError("input dimension mismatch")
    if spans.gate.rows != spans.up.rows or spans.down.cols != spans.gate.rows:
        raise ValueError("hidden dimension mismatch")
    if spans.down.rows != len(x):
        raise ValueError("output dimension mismatch")
    requested = [spans.gate, spans.up, spans.down]
    if any(s.offset < 0 or s.rows <= 0 or s.cols <= 0 for s in requested):
        raise ValueError("invalid span")
    ranges = sorted((s.offset, s.offset + s.size) for s in requested)
    if any(b > c for (_, b), (c, _) in zip(ranges, ranges[1:])):
        raise ValueError("overlapping matrix spans")
    if max(s.size for s in requested) > max_inflight_bytes:
        raise ValueError("matrix exceeds in-flight limit")
    with StorageLoader(max_workers=1, max_inflight_bytes=max_inflight_bytes) as loader:
        matrices = []
        for span in requested:
            data = loader.submit(Block(str(path), span.offset, span.size)).result()
            values = unpack("<" + str(span.rows * span.cols) + "f", data)
            if any(not isfinite(v) for v in values):
                raise ValueError("nonfinite weight")
            matrices.append([list(values[i * span.cols:(i + 1) * span.cols])
                             for i in range(span.rows)])
    return feedforward(x, *matrices)
