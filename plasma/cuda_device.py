"""Original, synchronous CUDA Driver API adapter for verified weight bytes.

No inference kernels, streams or asynchronous GPU transfers are provided.
The host bytes must remain alive until the synchronous upload returns.
"""

import ctypes
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import RLock


class CudaError(RuntimeError):
    def __init__(self, operation: str, code: int, description: str = ""):
        self.operation, self.code = operation, code
        super().__init__(f"{operation} failed with CUDA error {code}"
                         + (f": {description}" if description else ""))


@dataclass(frozen=True)
class CudaBuffer:
    address: int
    size: int
    _owner: object = field(repr=False, compare=False)


class CudaDeviceAdapter:
    """Retain one primary context and upload bytes through the driver API.

    ``close`` requires all buffers to have been released first. Use a
    ModelPool context inside this adapter's context so pool.close frees
    device handles before the CUDA context is released.
    """

    def __init__(self, ordinal: int = 0, library=None):
        if not isinstance(ordinal, int) or ordinal < 0:
            raise ValueError("invalid CUDA device ordinal")
        try:
            self._lib = library if library is not None else ctypes.CDLL("libcuda.so.1")
        except OSError as error:
            raise RuntimeError("CUDA driver library is unavailable") from error
        self._bind("cuInit", [ctypes.c_uint])
        self._bind("cuDeviceGet", [ctypes.POINTER(ctypes.c_int), ctypes.c_int])
        self._bind("cuDevicePrimaryCtxRetain", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int])
        self._bind("cuDevicePrimaryCtxRelease", [ctypes.c_int])
        self._bind("cuCtxGetCurrent", [ctypes.POINTER(ctypes.c_void_p)])
        self._bind("cuCtxSetCurrent", [ctypes.c_void_p])
        self._bind("cuMemAlloc_v2", [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t])
        self._bind("cuMemcpyHtoD_v2", [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t])
        self._bind("cuMemcpyDtoH_v2", [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t])
        self._bind("cuMemFree_v2", [ctypes.c_uint64])
        self._bind("cuMemGetInfo_v2", [ctypes.POINTER(ctypes.c_size_t),
                                       ctypes.POINTER(ctypes.c_size_t)])
        self._bind("cuGetErrorString", [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)])
        self._lock = RLock()
        self._owner = object()
        self._live: dict[int, CudaBuffer] = {}
        self._closed = False
        self._check("cuInit", self._lib.cuInit(0))
        device = ctypes.c_int()
        self._check("cuDeviceGet", self._lib.cuDeviceGet(ctypes.byref(device), ordinal))
        self._device = device.value
        context = ctypes.c_void_p()
        self._check("cuDevicePrimaryCtxRetain",
                    self._lib.cuDevicePrimaryCtxRetain(ctypes.byref(context), self._device))
        if not context.value:
            self._lib.cuDevicePrimaryCtxRelease(self._device)
            raise RuntimeError("CUDA returned a null primary context")
        self._context = context

    def _bind(self, name: str, args: list) -> None:
        function = getattr(self._lib, name)
        function.argtypes = args
        function.restype = ctypes.c_int

    def _check(self, operation: str, code: int) -> None:
        if code:
            message = ctypes.c_char_p()
            if self._lib.cuGetErrorString(code, ctypes.byref(message)) == 0 and message.value:
                description = message.value.decode("utf-8", errors="replace")
            else:
                description = ""
            raise CudaError(operation, code, description)

    @contextmanager
    def _current(self):
        if self._closed:
            raise RuntimeError("CUDA adapter is closed")
        previous = ctypes.c_void_p()
        self._check("cuCtxGetCurrent", self._lib.cuCtxGetCurrent(ctypes.byref(previous)))
        changed = previous.value != self._context.value
        if changed:
            self._check("cuCtxSetCurrent", self._lib.cuCtxSetCurrent(self._context))
        try:
            yield
        finally:
            if changed:
                self._check("cuCtxSetCurrent", self._lib.cuCtxSetCurrent(previous))

    def memory_info(self) -> tuple[int, int]:
        """Return driver-reported free and total bytes, not a future guarantee."""
        with self._lock, self._current():
            free, total = ctypes.c_size_t(), ctypes.c_size_t()
            self._check("cuMemGetInfo_v2", self._lib.cuMemGetInfo_v2(
                ctypes.byref(free), ctypes.byref(total)))
            return free.value, total.value

    @property
    def allocated_bytes(self) -> int:
        with self._lock:
            return sum(handle.size for handle in self._live.values())

    def allocate(self, size: int) -> CudaBuffer:
        """Reserve device bytes for bounded, synchronous chunk writes."""
        if type(size) is not int or size <= 0:
            raise ValueError("invalid CUDA allocation size")
        with self._lock, self._current():
            pointer = ctypes.c_uint64()
            self._check("cuMemAlloc_v2", self._lib.cuMemAlloc_v2(
                ctypes.byref(pointer), size))
            handle = CudaBuffer(pointer.value, size, self._owner)
            self._live[pointer.value] = handle
            return handle

    def write_chunk(self, handle: CudaBuffer, offset: int, data: bytes) -> None:
        """Copy one complete host chunk into an owned allocation at offset."""
        if (type(offset) is not int or offset < 0 or not isinstance(data, bytes)
                or not data):
            raise ValueError("invalid CUDA chunk")
        with self._lock, self._current():
            if (not isinstance(handle, CudaBuffer) or handle._owner is not self._owner
                    or self._live.get(handle.address) is not handle):
                raise ValueError("foreign or already freed CUDA buffer")
            if offset + len(data) > handle.size or handle.address + offset > (1 << 64) - 1:
                raise ValueError("CUDA chunk exceeds allocation")
            source = ctypes.c_char_p(data)
            self._check("cuMemcpyHtoD_v2", self._lib.cuMemcpyHtoD_v2(
                handle.address + offset, ctypes.cast(source, ctypes.c_void_p), len(data)))

    def upload(self, data: bytes) -> CudaBuffer:
        """Synchronously allocate and copy one immutable host buffer."""
        if not isinstance(data, bytes) or not data:
            raise ValueError("CUDA upload requires nonempty bytes")
        with self._lock, self._current():
            pointer = ctypes.c_uint64()
            self._check("cuMemAlloc_v2", self._lib.cuMemAlloc_v2(
                ctypes.byref(pointer), len(data)))
            try:
                source = ctypes.c_char_p(data)
                self._check("cuMemcpyHtoD_v2", self._lib.cuMemcpyHtoD_v2(
                    pointer.value, ctypes.cast(source, ctypes.c_void_p), len(data)))
            except BaseException:
                self._check("cuMemFree_v2", self._lib.cuMemFree_v2(pointer.value))
                raise
            handle = CudaBuffer(pointer.value, len(data), self._owner)
            self._live[pointer.value] = handle
            return handle

    def free(self, handle: object) -> None:
        with self._lock, self._current():
            if (not isinstance(handle, CudaBuffer) or handle._owner is not self._owner
                    or self._live.get(handle.address) is not handle):
                raise ValueError("foreign or already freed CUDA buffer")
            self._check("cuMemFree_v2", self._lib.cuMemFree_v2(handle.address))
            del self._live[handle.address]

    def download(self, handle: CudaBuffer, max_bytes: int = 1024 * 1024) -> bytes:
        """Read back a small test buffer to verify a hardware copy."""
        if max_bytes <= 0:
            raise ValueError("invalid diagnostic readback limit")
        with self._lock, self._current():
            if (not isinstance(handle, CudaBuffer) or handle._owner is not self._owner
                    or self._live.get(handle.address) is not handle):
                raise ValueError("foreign or already freed CUDA buffer")
            if handle.size > max_bytes:
                raise ValueError("readback exceeds diagnostic limit")
            output = ctypes.create_string_buffer(handle.size)
            self._check("cuMemcpyDtoH_v2", self._lib.cuMemcpyDtoH_v2(
                ctypes.cast(output, ctypes.c_void_p), handle.address, handle.size))
            return output.raw

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._live:
                raise RuntimeError("release device buffers before closing CUDA adapter")
            self._check("cuDevicePrimaryCtxRelease",
                        self._lib.cuDevicePrimaryCtxRelease(self._device))
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
