"""Bounded F32 CUDA dot probe; no quantized model execution or token decode."""

import ctypes
from math import isfinite
from pathlib import Path


class F32Dots:
    """Submit independent row/vector pairs to the local CUDA shared library.

    The caller must provide a library built from this checkout's CUDA source.
    Compilation and loading are explicit; no downloaded binary is executed.
    """

    def __init__(self, library: str | Path):
        self._lib = ctypes.CDLL(str(library))
        self._call = self._lib.plasma_f32_dots
        self._call.argtypes = (ctypes.POINTER(ctypes.c_float),
                               ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                               ctypes.c_int, ctypes.POINTER(ctypes.c_float))
        self._call.restype = ctypes.c_int

    def dots(self, rows: tuple[tuple[float, ...], ...],
             vectors: tuple[tuple[float, ...], ...]) -> tuple[float, ...]:
        count = len(rows)
        if (not 2 <= count <= 8 or count != len(vectors) or
                not 1 <= len(rows[0]) <= 4096):
            raise ValueError("CUDA probe needs 2-8 aligned bounded rows")
        width = len(rows[0])
        if any(len(row) != width or len(vector) != width
               for row, vector in zip(rows, vectors)):
            raise ValueError("CUDA probe needs equal-width rows and vectors")
        flat_rows = [value for row in rows for value in row]
        flat_vectors = [value for vector in vectors for value in vector]
        if any(not isfinite(value) for value in flat_rows + flat_vectors):
            raise ValueError("nonfinite CUDA probe input")
        weights = (ctypes.c_float * (count * width))(*flat_rows)
        inputs = (ctypes.c_float * (count * width))(*flat_vectors)
        if any(not isfinite(value) for value in weights) or any(
                not isfinite(value) for value in inputs):
            raise ValueError("input overflows F32")
        results = (ctypes.c_float * count)()
        status = self._call(weights, inputs, width, count, results)
        if status != 0:
            raise RuntimeError(f"CUDA F32 probe failed (runtime status {status})")
        if any(not isfinite(value) for value in results):
            raise RuntimeError("nonfinite CUDA F32 result")
        return tuple(results)
