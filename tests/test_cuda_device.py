import ctypes
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.cuda_smoke import run as run_smoke
from benchmarks.chunked_cuda_smoke import run as run_chunked_smoke
from plasma.cuda_device import CudaDeviceAdapter, CudaError
from plasma.multimodel import ModelBlock, ModelPool


class Function:
    def __init__(self, callback):
        self.callback = callback
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.callback(*args)


class FakeDriver:
    def __init__(self, free_bytes=4096, total_bytes=8192):
        self.current = 0x333
        self.context = 0x456
        self.next_ptr = 0x1000
        self.allocations = {}
        self.fail_copy = False
        self.releases = 0
        self.free_bytes, self.total_bytes = free_bytes, total_bytes
        for name in ("cuInit", "cuDeviceGet", "cuDevicePrimaryCtxRetain",
                     "cuDevicePrimaryCtxRelease", "cuCtxGetCurrent", "cuCtxSetCurrent",
                     "cuMemAlloc_v2", "cuMemcpyHtoD_v2", "cuMemcpyDtoH_v2", "cuMemFree_v2",
                     "cuMemGetInfo_v2", "cuGetErrorString"):
            setattr(self, name, Function(getattr(self, f"_{name}")))

    def _cuInit(self, flags):
        return 0 if flags == 0 else 1

    def _cuDeviceGet(self, output, ordinal):
        output._obj.value = ordinal
        return 0

    def _cuDevicePrimaryCtxRetain(self, output, device):
        output._obj.value = self.context
        return 0

    def _cuDevicePrimaryCtxRelease(self, device):
        self.releases += 1
        return 0

    def _cuCtxGetCurrent(self, output):
        output._obj.value = self.current
        return 0

    def _cuCtxSetCurrent(self, context):
        self.current = context.value
        return 0

    def _cuMemAlloc_v2(self, output, size):
        output._obj.value = self.next_ptr
        self.allocations[self.next_ptr] = None
        self.next_ptr += size + 64
        return 0

    def _cuMemcpyHtoD_v2(self, destination, source, size):
        if self.fail_copy:
            return 2
        self.allocations[destination] = ctypes.string_at(source, size)
        return 0

    def _cuMemFree_v2(self, address):
        del self.allocations[address]
        return 0

    def _cuMemcpyDtoH_v2(self, destination, source, size):
        ctypes.memmove(destination, self.allocations[source], size)
        return 0

    def _cuMemGetInfo_v2(self, free, total):
        free._obj.value = self.free_bytes
        total._obj.value = self.total_bytes
        return 0

    def _cuGetErrorString(self, code, output):
        output._obj.value = b"simulated transfer failure"
        return 0


class ChunkDriver(FakeDriver):
    def _cuMemAlloc_v2(self, output, size):
        result = super()._cuMemAlloc_v2(output, size)
        self.allocations[output._obj.value] = bytearray(size)
        return result

    def _cuMemcpyHtoD_v2(self, destination, source, size):
        if self.fail_copy:
            return 2
        for base, payload in self.allocations.items():
            offset = destination - base
            if 0 <= offset and offset + size <= len(payload):
                payload[offset:offset + size] = ctypes.string_at(source, size)
                return 0
        return 2

    def _cuMemcpyDtoH_v2(self, destination, source, size):
        ctypes.memmove(destination, bytes(self.allocations[source]), size)
        return 0


class CudaDeviceTests(unittest.TestCase):
    def test_synchronous_chunk_offsets_and_cleanup(self):
        driver = ChunkDriver()
        with CudaDeviceAdapter(library=driver) as device:
            handle = device.allocate(6)
            device.write_chunk(handle, 0, b"abc")
            device.write_chunk(handle, 3, b"\x00XY")
            self.assertEqual(device.download(handle), b"abc\x00XY")
            self.assertEqual(device.allocated_bytes, 6)
            for offset, chunk in ((6, b"z"), (-1, b"z"), (0, b"")):
                with self.subTest(offset=offset), self.assertRaises(ValueError):
                    device.write_chunk(handle, offset, chunk)
            driver.fail_copy = True
            with self.assertRaises(CudaError):
                device.write_chunk(handle, 0, b"z")
            self.assertEqual(device.allocated_bytes, 6)
            device.free(handle)
            self.assertFalse(driver.allocations)
        self.assertEqual(driver.current, 0x333)

    def test_binary_upload_cleanup_context_and_double_free(self):
        driver = FakeDriver()
        with CudaDeviceAdapter(library=driver) as device:
            self.assertEqual(device.memory_info(), (4096, 8192))
            handle = device.upload(b"\x00\xff\x00X")
            self.assertEqual(driver.allocations[handle.address], b"\x00\xff\x00X")
            self.assertEqual(device.download(handle), b"\x00\xff\x00X")
            with self.assertRaises(ValueError):
                device.download(handle, max_bytes=3)
            self.assertEqual(device.allocated_bytes, 4)
            self.assertEqual(driver.current, 0x333)
            with self.assertRaises(RuntimeError):
                device.close()
            device.free(handle)
            with self.assertRaises(ValueError):
                device.free(handle)
            with self.assertRaises(ValueError):
                device.download(handle)
        self.assertEqual(driver.releases, 1)

    def test_copy_error_frees_allocation_without_live_handle(self):
        driver = FakeDriver()
        driver.fail_copy = True
        with CudaDeviceAdapter(library=driver) as device:
            with self.assertRaises(CudaError) as caught:
                device.upload(b"abc")
            self.assertEqual(caught.exception.operation, "cuMemcpyHtoD_v2")
            self.assertEqual(device.allocated_bytes, 0)
            self.assertFalse(driver.allocations)
            self.assertEqual(driver.current, 0x333)

    def test_reject_foreign_buffer(self):
        first, second = FakeDriver(), FakeDriver()
        with CudaDeviceAdapter(library=first) as a, CudaDeviceAdapter(library=second) as b:
            handle = a.upload(b"abc")
            with self.assertRaises(ValueError):
                b.free(handle)
            a.free(handle)

    def test_two_models_share_real_adapter_contract(self):
        driver = FakeDriver()
        with tempfile.TemporaryDirectory() as directory:
            blocks = []
            for model, data in (("chat", b"ab\x00d"), ("code", b"1234")):
                path = Path(directory) / f"{model}.bin"
                path.write_bytes(data)
                blocks.append(ModelBlock(model, "weights", str(path), 0, len(data),
                                         hashlib.sha256(data).hexdigest()))
            with CudaDeviceAdapter(library=driver) as device:
                with ModelPool(8, 8, device) as pool:
                    futures = [pool.stage(block) for block in blocks]
                    for future in futures:
                        future.result()
                    for block in blocks:
                        with pool.lease(block.model, block.name) as resident:
                            self.assertEqual(driver.allocations[resident.device_handle.address],
                                             resident.data)
                            self.assertEqual(device.download(resident.device_handle), resident.data)
                    self.assertEqual(device.allocated_bytes, 8)
                self.assertEqual(device.allocated_bytes, 0)
                self.assertFalse(driver.allocations)

    def test_smoke_script_logic_with_fake_driver(self):
        driver = FakeDriver(64 * 1024 * 1024, 128 * 1024 * 1024)
        adapter = CudaDeviceAdapter(library=driver)
        with patch("benchmarks.cuda_smoke.CudaDeviceAdapter", return_value=adapter):
            result = run_smoke()
        self.assertEqual(result["models"], 2)
        self.assertEqual(result["bytes_each"], 262144)
        self.assertFalse(driver.allocations)
        self.assertEqual(driver.releases, 1)

    def test_chunked_smoke_logic_with_fake_driver_is_not_hardware_evidence(self):
        driver = ChunkDriver(64 * 1024 * 1024, 128 * 1024 * 1024)
        adapter = CudaDeviceAdapter(library=driver)
        with patch("benchmarks.chunked_cuda_smoke.CudaDeviceAdapter", return_value=adapter):
            result = run_chunked_smoke()
        self.assertEqual((result["models"], result["chunk_bytes"]), (2, 262144))
        self.assertFalse(driver.allocations)
        self.assertEqual(driver.releases, 1)


if __name__ == "__main__":
    unittest.main()
