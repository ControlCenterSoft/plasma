"""Independent symmetric per-row int8 matrix-vector CPU reference."""
from dataclasses import dataclass
from math import isfinite
from struct import unpack_from


@dataclass(frozen=True)
class Int8Matrix:
    rows: int
    cols: int
    payload: bytes
    scales: tuple[float, ...]

    def __post_init__(self):
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError('invalid shape')
        if len(self.payload) != self.rows * self.cols or len(self.scales) != self.rows:
            raise ValueError('invalid quantized payload')
        if any(not isfinite(s) or s <= 0 for s in self.scales):
            raise ValueError('invalid scales')

    def matvec(self, x: list[float]) -> list[float]:
        if len(x) != self.cols or any(not isfinite(v) for v in x):
            raise ValueError('invalid vector')
        return [self.scales[r] * sum(unpack_from('<b', self.payload, r*self.cols+c)[0] * x[c]
                                     for c in range(self.cols)) for r in range(self.rows)]


def quantize_rows(matrix: list[list[float]]) -> Int8Matrix:
    if not matrix or not matrix[0]:
        raise ValueError('empty matrix')
    cols = len(matrix[0])
    if any(len(row) != cols or any(not isfinite(v) for v in row) for row in matrix):
        raise ValueError('invalid matrix')
    payload = bytearray()
    scales = []
    for row in matrix:
        peak = max(abs(v) for v in row)
        scale = peak / 127 if peak else 1.0
        scales.append(scale)
        for value in row:
            q = max(-127, min(127, round(value / scale)))
            payload.append(q & 255)
    return Int8Matrix(len(matrix), cols, bytes(payload), tuple(scales))
