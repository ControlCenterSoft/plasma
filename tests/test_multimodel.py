import hashlib
import tempfile
import threading
import unittest
from pathlib import Path

from plasma.multimodel import ModelBlock, ModelPool


class Device:
    def __init__(self):
        self.live = set()
        self.freed = []

    def upload(self, data):
        handle = object()
        self.live.add(handle)
        return handle

    def free(self, handle):
        self.live.remove(handle)
        self.freed.append(handle)


class ModelPoolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def block(self, model, data, name="weights", digest=None):
        path = Path(self.temp.name) / f"{model}-{name}.bin"
        path.write_bytes(data)
        return ModelBlock(model, name, str(path), 0, len(data),
                          digest or hashlib.sha256(data).hexdigest())

    def test_two_models_resident_at_once_and_namespaced(self):
        device = Device()
        a = self.block("chat", b"aaaa")
        b = self.block("code", b"bbbb")
        with ModelPool(8, 8, device) as pool:
            first = pool.stage(a)
            second = pool.stage(b)
            self.assertEqual((first.result(), second.result()), (("chat", "weights"), ("code", "weights")))
            self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")), (8, 8))
            with pool.lease("chat", "weights") as one, pool.lease("code", "weights") as two:
                self.assertIn(one.device_handle, device.live)
                self.assertIn(two.device_handle, device.live)
                self.assertNotEqual(one.device_handle, two.device_handle)
            pool.ledger.check()
        self.assertFalse(device.live)

    def test_inflight_reads_of_both_models_overlap(self):
        a = self.block("a", b"1234")
        b = self.block("b", b"5678")
        barrier = threading.Barrier(2, timeout=3)
        with ModelPool(8, 0) as pool:
            original = pool._loader._read

            def read(block):
                barrier.wait()
                return original(block)

            pool._loader._read = read
            fa = pool.stage(a)
            fb = pool.stage(b)
            self.assertEqual(fa.result(timeout=5), ("a", "weights"))
            self.assertEqual(fb.result(timeout=5), ("b", "weights"))

    def test_eviction_respects_leases_and_falls_back_to_ram(self):
        device = Device()
        a = self.block("a", b"1234")
        b = self.block("b", b"5678")
        c = self.block("c", b"9999")
        with ModelPool(8, 4, device) as pool:
            pool.stage(a).result()
            with pool.lease("a", "weights"):
                pool.stage(b).result()
                with pool.lease("b", "weights") as resident:
                    self.assertIsNone(resident.device_handle)
                    with self.assertRaises(BufferError):
                        pool.stage(c)
                self.assertEqual(pool.ledger.used("gpu"), 4)
            self.assertTrue(pool.promote("b", "weights"))
            self.assertEqual(pool.ledger.used("gpu"), 4)
            self.assertEqual(len(device.freed), 1)
            pool.stage(c).result()
            pool.ledger.check()

    def test_failed_integrity_releases_both_reservations(self):
        device = Device()
        bad = self.block("bad", b"data", digest="0" * 64)
        good = self.block("good", b"data")
        with ModelPool(4, 4, device) as pool:
            with self.assertRaisesRegex(ValueError, "integrity"):
                pool.stage(bad).result()
            self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")), (0, 0))
            pool.stage(good).result()
            with pool.lease("good", "weights") as resident:
                self.assertEqual(resident.data, b"data")

    def test_device_failure_rolls_back_without_evicting_unrelated_model(self):
        class FailingDevice(Device):
            def upload(self, data):
                raise OSError("device transfer failed")

        a = self.block("a", b"1234")
        with ModelPool(4, 4, FailingDevice()) as pool:
            with self.assertRaisesRegex(OSError, "transfer failed"):
                pool.stage(a).result()
            self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")), (0, 0))
            pool.stage(a, prefer_gpu=False).result()
            with pool.lease("a", "weights") as resident:
                self.assertEqual(resident.data, b"1234")

    def test_oversized_gpu_request_does_not_evict_existing_handle(self):
        device = Device()
        a = self.block("a", b"1234")
        b = self.block("b", b"123456")
        with ModelPool(10, 4, device) as pool:
            pool.stage(a).result()
            with pool.lease("a", "weights") as first:
                handle = first.device_handle
            pool.stage(b).result()
            self.assertIn(handle, device.live)
            with pool.lease("b", "weights") as second:
                self.assertIsNone(second.device_handle)

    def test_duplicate_identity_and_close_with_lease(self):
        a = self.block("a", b"1234")
        pool = ModelPool(4, 0)
        try:
            self.assertIs(pool.stage(a), pool.stage(a))
            pool.stage(a).result()
            with pool.lease("a", "weights"):
                with self.assertRaises(RuntimeError):
                    pool.close()
                with self.assertRaises(ValueError):
                    pool.stage(ModelBlock("a", "weights", a.path, 0, 4, "0" * 64))
            pool.close()
        finally:
            pool.close()


if __name__ == "__main__":
    unittest.main()
