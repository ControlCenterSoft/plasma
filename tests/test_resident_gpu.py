"""Exercise the shared ModelPool ledger and two retained CUDA row handles."""

import ctypes
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import unittest
from unittest.mock import patch

from plasma.multimodel import ModelBlock, ModelPool
from plasma.resident_gpu import ResidentQuantizedDevice
from plasma.task_placement import Demand, Task, use_tasks


class _Function:
    argtypes = None
    restype = None

    def __init__(self, func):
        self.func = func

    def __call__(self, *args):
        return self.func(*args)


class _FakeLibrary:
    def __init__(self):
        self.rows = {}
        self.next_handle = 1000
        self.mutex = Lock()
        self.executions = 0
        self.plasma_quantized_stage = _Function(self.stage)
        self.plasma_quantized_release = _Function(self.release)
        self.plasma_quantized_memory_info = _Function(self.memory_info)
        self.plasma_quantized_resident_dots = _Function(self.execute)

    def stage(self, source, size, result):
        with self.mutex:
            address = self.next_handle
            self.next_handle += 1
            self.rows[address] = bytes(source[:size])
            ctypes.cast(result, ctypes.POINTER(ctypes.c_void_p))[0] = address
        return 0

    def release(self, pointer):
        del self.rows[pointer.value]
        return 0

    def memory_info(self, free, total):
        ctypes.cast(free, ctypes.POINTER(ctypes.c_size_t))[0] = 1 << 30
        ctypes.cast(total, ctypes.POINTER(ctypes.c_size_t))[0] = 2 << 30
        return 0

    def execute(self, handles, kinds, vectors, width, count, results):
        assert 1 <= count <= 2 and width == 256
        for index in range(count):
            assert len(self.rows[handles[index]]) == (272 if kinds[index] == 8 else 136)
        self.executions += 1
        for index in range(count):
            results[index] = vectors[index * width] * (2 if kinds[index] == 8 else 3)
        return 0


class ResidentGpuTests(unittest.TestCase):
    def setUp(self):
        self.fake = _FakeLibrary()
        with patch("plasma.resident_gpu.ctypes.CDLL", return_value=self.fake):
            self.device = ResidentQuantizedDevice("/trusted/test.so")

    def test_pool_pins_two_models_and_reuses_gpu_handles(self):
        with TemporaryDirectory() as directory:
            blocks = []
            for model, row in (("a", bytes([17]) + bytes(271)),
                               ("b", bytes([29]) + bytes(135))):
                path = Path(directory) / (model + ".bin")
                path.write_bytes(row)
                blocks.append(ModelBlock(model, "row", str(path), 0,
                                         len(row), sha256(row).hexdigest()))
            tasks = [Task(block.model, block.model, (Demand(block, 1.0),))
                     for block in blocks]
            with self.device as device, ModelPool(408, 408, device) as pool:
                with use_tasks(pool, tasks) as session:
                    handles = tuple(session.blocks[(block.model, "row")].device_handle
                                    for block in blocks)
                    self.assertTrue(all(handles))
                    self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                                     (408, 408))
                    vectors = (((1.0,) + (0.0,) * 255),
                               ((2.0,) + (0.0,) * 255))
                    for _ in range(2):
                        self.assertEqual(device.dots(handles, (8, 23), vectors),
                                         (2.0, 6.0))
                    self.assertEqual(device.uploads, 2)
                    self.assertEqual(device.allocated_bytes, 408)
                    pool.ledger.check()
                with self.assertRaisesRegex(ValueError, "independent"):
                    device.dots((handles[0], handles[0]), (8, 8), vectors)
                with self.assertRaisesRegex(ValueError, "mismatched"):
                    device.dots((handles[0], 9999), (8, 23), vectors)
            self.assertEqual(self.fake.executions, 2)
            self.assertEqual(self.fake.rows, {})
            self.assertEqual(self.device.allocated_bytes, 0)

    def test_invalid_upload_and_close_with_live_handle(self):
        with self.assertRaises(ValueError):
            self.device.upload(b"")
        first = self.device.upload(b"x")
        with self.assertRaisesRegex(RuntimeError, "still owns"):
            self.device.close()
        self.device.free(first)
        with self.assertRaises(ValueError):
            self.device.free(first)
        self.device.close()

    def test_priority_switches_gpu_row_while_other_model_stays_in_ram(self):
        with TemporaryDirectory() as directory:
            blocks = []
            for model, row in (("a", bytes([17]) + bytes(271)),
                               ("b", bytes([29]) + bytes(135))):
                path = Path(directory) / (model + ".bin")
                path.write_bytes(row)
                blocks.append(ModelBlock(model, "row", str(path), 0,
                                         len(row), sha256(row).hexdigest()))
            with self.device as device, ModelPool(408, 272, device) as pool:
                for hot, expected in (("a", 2.0), ("b", 3.0)):
                    tasks = [Task(block.model, block.model, (Demand(
                        block, 10.0 if block.model == hot else 1.0),))
                        for block in blocks]
                    with use_tasks(pool, tasks) as session:
                        hot_row = session.blocks[(hot, "row")]
                        cold = "b" if hot == "a" else "a"
                        cold_row = session.blocks[(cold, "row")]
                        self.assertEqual(session.placement.actual_gpu, ((hot, "row"),))
                        self.assertIsNone(cold_row.device_handle)
                        self.assertIsNotNone(cold_row.data)
                        self.assertEqual(device.dots((hot_row.device_handle,),
                                                     (8 if hot == "a" else 23,),
                                                     (((1.0,) + (0.0,) * 255),)),
                                         (expected,))
                        self.assertEqual((pool.ledger.used("ram"),
                                          pool.ledger.used("gpu")),
                                         (408, 272 if hot == "a" else 136))
                self.assertEqual(device.uploads, 2)
            self.assertEqual(self.fake.rows, {})
            self.assertEqual(self.fake.executions, 2)


if __name__ == "__main__":
    unittest.main()
