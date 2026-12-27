"""Bounded runtime-owned CUDA handles for selected quantized model rows.

This DeviceAdapter uploads verified bytes once and lends ready handles to the
shared ModelPool ledger. It is an experimental row backend, not a model engine.
"""

import ctypes
from math import isfinite
from pathlib import Path
from threading import RLock


class ResidentQuantizedDevice:
    """Keep selected rows in GPU memory across several bounded dot calls."""

    def __init__(self, library: str | Path):
        self._lib = ctypes.CDLL(str(library))
        self._stage = self._lib.plasma_quantized_stage
        self._stage.argtypes = (ctypes.POINTER(ctypes.c_ubyte), ctypes.c_size_t,
                                ctypes.POINTER(ctypes.c_void_p))
        self._stage.restype = ctypes.c_int
        self._release = self._lib.plasma_quantized_release
        self._release.argtypes = (ctypes.c_void_p,)
        self._release.restype = ctypes.c_int
        self._info = self._lib.plasma_quantized_memory_info
        self._info.argtypes = (ctypes.POINTER(ctypes.c_size_t),
                               ctypes.POINTER(ctypes.c_size_t))
        self._info.restype = ctypes.c_int
        self._execute = self._lib.plasma_quantized_resident_dots
        self._execute.argtypes = (ctypes.POINTER(ctypes.c_void_p),
                                  ctypes.POINTER(ctypes.c_int),
                                  ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                                  ctypes.c_int, ctypes.POINTER(ctypes.c_float))
        self._execute.restype = ctypes.c_int
        self._lock = RLock()
        self._live: dict[int, int] = {}
        self._inflight = 0
        self._uploads = 0
        self._closed = False

    def upload(self, data: bytes) -> int:
        if type(data) is not bytes or not 1 <= len(data) <= 4352:
            raise ValueError("resident GPU row upload exceeds bounded size")
        with self._lock:
            if self._closed:
                raise RuntimeError("resident GPU device is closed")
            self._inflight += 1
        try:
            source = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
            handle = ctypes.c_void_p()
            status = self._stage(source, len(data), ctypes.byref(handle))
            if status != 0 or not handle.value:
                raise RuntimeError(f"resident GPU upload failed (runtime status {status})")
            with self._lock:
                if handle.value in self._live:
                    raise AssertionError("duplicate resident GPU handle")
                self._live[handle.value] = len(data)
                self._uploads += 1
            return handle.value
        finally:
            with self._lock:
                self._inflight -= 1

    def free(self, handle: int) -> None:
        with self._lock:
            if type(handle) is not int or handle not in self._live:
                raise ValueError("foreign or already freed GPU row handle")
            status = self._release(ctypes.c_void_p(handle))
            if status != 0:
                raise RuntimeError(f"resident GPU release failed (runtime status {status})")
            del self._live[handle]

    def memory_info(self) -> tuple[int, int]:
        with self._lock:
            if self._closed:
                raise RuntimeError("resident GPU device is closed")
            free, total = ctypes.c_size_t(), ctypes.c_size_t()
            status = self._info(ctypes.byref(free), ctypes.byref(total))
            if status != 0 or not 0 <= free.value <= total.value:
                raise RuntimeError(f"resident GPU memory probe failed (runtime status {status})")
            return free.value, total.value

    @property
    def allocated_bytes(self) -> int:
        with self._lock:
            return sum(self._live.values())

    @property
    def uploads(self) -> int:
        with self._lock:
            return self._uploads

    def dots(self, handles: tuple[int, ...], kinds: tuple[int, ...],
             vectors: tuple[tuple[float, ...], ...]) -> tuple[float, ...]:
        count = len(handles)
        if (not 2 <= count <= 8 or count != len(kinds) or
                count != len(vectors) or not 1 <= len(vectors[0]) <= 4096):
            raise ValueError("resident CUDA probe needs 2-8 aligned pairs")
        width = len(vectors[0])
        for kind, vector in zip(kinds, vectors):
            if type(kind) is not int or kind not in (8, 23) or len(vector) != width:
                raise ValueError("invalid resident CUDA row layout")
            if width % (32 if kind == 8 else 256):
                raise ValueError("unaligned resident CUDA row")
        flat = [value for vector in vectors for value in vector]
        if any(not isfinite(value) for value in flat):
            raise ValueError("nonfinite resident CUDA input")
        inputs = (ctypes.c_float * (count * width))(*flat)
        if any(not isfinite(value) for value in inputs):
            raise ValueError("resident CUDA input overflows F32")
        with self._lock:
            if self._closed:
                raise RuntimeError("resident GPU device is closed")
            if len(set(handles)) != count:
                raise ValueError("resident models require independent GPU handles")
            for handle, kind in zip(handles, kinds):
                expected = width // (32 if kind == 8 else 256) * (
                    34 if kind == 8 else 136)
                if (type(handle) is not int or self._live.get(handle) != expected):
                    raise ValueError("unleased or mismatched resident GPU handle")
            native_handles = (ctypes.c_void_p * count)(*handles)
            native_types = (ctypes.c_int * count)(*kinds)
            results = (ctypes.c_float * count)()
            status = self._execute(native_handles, native_types, inputs,
                                   width, count, results)
            if status != 0:
                raise RuntimeError(f"resident GPU dot failed (runtime status {status})")
            if any(not isfinite(value) for value in results):
                raise RuntimeError("nonfinite resident GPU result")
            return tuple(results)

    def close(self) -> None:
        with self._lock:
            if self._live or self._inflight:
                raise RuntimeError("resident GPU device still owns model rows")
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
