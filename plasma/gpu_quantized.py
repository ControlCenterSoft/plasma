"""Explicit, bounded CUDA dot probe over original GGUF Q8_0/IQ4_XS bytes."""

import ctypes
from math import isfinite
from pathlib import Path


class QuantizedDots:
    """Use a locally built CUDA library, without converting rows to F32 on CPU."""

    def __init__(self, library: str | Path):
        self._lib = ctypes.CDLL(str(library))
        self._call = self._lib.plasma_quantized_dots
        self._call.argtypes = (ctypes.POINTER(ctypes.c_ubyte), ctypes.c_size_t,
                               ctypes.POINTER(ctypes.c_int),
                               ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                               ctypes.c_int, ctypes.POINTER(ctypes.c_float))
        self._call.restype = ctypes.c_int

    def dots(self, rows: tuple[bytes, ...], kinds: tuple[int, ...],
             vectors: tuple[tuple[float, ...], ...]) -> tuple[float, ...]:
        count = len(rows)
        if (not 2 <= count <= 8 or count != len(kinds) or
                count != len(vectors) or not vectors or
                not 1 <= len(vectors[0]) <= 4096):
            raise ValueError("CUDA probe needs 2-8 bounded aligned pairs")
        width = len(vectors[0])
        sizes = []
        for row, kind, vector in zip(rows, kinds, vectors):
            if type(kind) is not int or kind not in (8, 23):
                raise ValueError("unsupported GPU quantization")
            if type(row) is not bytes:
                raise ValueError("quantized GPU row must be bytes")
            block, bytes_per_block = ((32, 34) if kind == 8 else (256, 136))
            if (width % block or len(row) != width // block * bytes_per_block
                    or len(vector) != width):
                raise ValueError("invalid quantized GPU row shape")
            sizes.append(len(row))
        flat = [value for vector in vectors for value in vector]
        if any(not isfinite(value) for value in flat):
            raise ValueError("nonfinite CUDA vector")
        inputs = (ctypes.c_float * (count * width))(*flat)
        if any(not isfinite(value) for value in inputs):
            raise ValueError("CUDA vector overflows F32")
        weights = (ctypes.c_ubyte * sum(sizes)).from_buffer_copy(b"".join(rows))
        types = (ctypes.c_int * count)(*kinds)
        results = (ctypes.c_float * count)()
        status = self._call(weights, sum(sizes), types, inputs,
                            width, count, results)
        if status != 0:
            raise RuntimeError(f"CUDA quantized probe failed (runtime status {status})")
        if any(not isfinite(value) for value in results):
            raise RuntimeError("nonfinite CUDA quantized result")
        return tuple(results)
