"""Versioned file-backed INT8 CPU expert reference (Plasma test format)."""
from math import exp, isfinite
from pathlib import Path
from struct import Struct, pack, unpack
from .quantized import Int8Matrix

MAGIC = b"PLQ1"
HEADER = Struct("<4sIIII")
MAX_PAYLOAD = 256 * 1024 * 1024

def _matrix_bytes(m: Int8Matrix) -> bytes:
    return pack("<" + "f" * m.rows, *m.scales) + m.payload

def write_expert(path: str | Path, gate: Int8Matrix, up: Int8Matrix, down: Int8Matrix) -> None:
    if gate.rows != up.rows or gate.cols != up.cols or down.rows != gate.cols or down.cols != gate.rows:
        raise ValueError("incompatible expert shapes")
    sections = [_matrix_bytes(m) for m in (gate, up, down)]
    if any(len(s) > MAX_PAYLOAD for s in sections):
        raise ValueError("matrix exceeds format limit")
    with open(path, "wb") as stream:
        stream.write(HEADER.pack(MAGIC, gate.cols, gate.rows, len(sections[0]), len(sections[1])))
        for section in sections:
            stream.write(section)

def _read_exact(stream, n: int) -> bytes:
    data = stream.read(n)
    if len(data) != n:
        raise EOFError("truncated quantized expert")
    return data

def _read_matrix(stream, rows: int, cols: int) -> Int8Matrix:
    n = rows * (cols + 4)
    if n > MAX_PAYLOAD:
        raise ValueError("matrix exceeds format limit")
    scales = unpack("<" + "f" * rows, _read_exact(stream, rows * 4))
    weights = _read_exact(stream, rows * cols)
    return Int8Matrix(rows, cols, weights, tuple(scales))

def load_expert(path: str | Path) -> tuple[Int8Matrix, Int8Matrix, Int8Matrix]:
    with open(path, "rb") as stream:
        magic, width, hidden, gate_len, up_len = HEADER.unpack(_read_exact(stream, HEADER.size))
        if magic != MAGIC or not (0 < width <= 65536 and 0 < hidden <= 65536):
            raise ValueError("invalid quantized expert header")
        if gate_len != hidden * (width + 4) or up_len != gate_len:
            raise ValueError("invalid quantized matrix lengths")
        gate = _read_matrix(stream, hidden, width)
        up = _read_matrix(stream, hidden, width)
        down = _read_matrix(stream, width, hidden)
        if stream.read(1):
            raise ValueError("unexpected trailing data")
        return gate, up, down

def _silu(x: float) -> float:
    if x >= 0:
        return x / (1 + exp(-x))
    e = exp(x)
    return x * e / (1 + e)

def execute_expert(path: str | Path, x: list[float]) -> list[float]:
    gate, up, down = load_expert(path)
    if len(x) != gate.cols or any(not isfinite(v) for v in x):
        raise ValueError("invalid expert input")
    hidden = [_silu(a) * b for a, b in zip(gate.matvec(x), up.matvec(x))]
    return down.matvec(hidden)
