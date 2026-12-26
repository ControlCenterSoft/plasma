import hashlib
import tempfile
import unittest
from pathlib import Path

from plasma.multimodel import ModelBlock, ModelPool
from plasma.task_placement import Demand, Task, use_tasks


class Device:
    def __init__(self):
        self.live = set()

    def upload(self, data):
        handle = object()
        self.live.add(handle)
        return handle

    def free(self, handle):
        self.live.remove(handle)


class RequestLifetimeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def block(self, model, data=b"1234", digest=None):
        path = Path(self.directory.name) / f"{model}.bin"
        path.write_bytes(data)
        return ModelBlock(model, "weights", str(path), 0, len(data),
                          digest or hashlib.sha256(data).hexdigest())

    @staticmethod
    def tasks(a, b, first_heat=1, second_heat=1):
        return [Task("chat", a.model, (Demand(a, first_heat),)),
                Task("code", b.model, (Demand(b, second_heat),))]

    def test_two_models_cannot_be_evicted_during_request(self):
        a, b, c = self.block("a"), self.block("b"), self.block("c")
        device = Device()
        with ModelPool(8, 8, device) as pool:
            with use_tasks(pool, self.tasks(a, b)) as session:
                self.assertEqual(len(session.blocks), 2)
                self.assertEqual(session.placement.actual_gpu,
                                 (("a", "weights"), ("b", "weights")))
                handles = [resident.device_handle for resident in session.blocks.values()]
                with self.assertRaises(BufferError):
                    pool.stage(c)
                self.assertTrue(all(handle in device.live for handle in handles))
                with self.assertRaises(RuntimeError):
                    pool.close()
            pool.stage(c).result()
            self.assertEqual(pool.ledger.used("ram"), 8)
            pool.ledger.check()

    def test_other_request_falls_back_to_ram_while_gpu_is_leased(self):
        a, b, c = self.block("a"), self.block("b"), self.block("c")
        device = Device()
        with ModelPool(12, 8, device) as pool:
            with use_tasks(pool, self.tasks(a, b)) as session:
                handles = {key: resident.device_handle for key, resident in session.blocks.items()}
                pool.stage(c).result()
                with pool.lease("c", "weights") as resident:
                    self.assertIsNone(resident.device_handle)
                self.assertTrue(all(h in device.live for h in handles.values()))
            self.assertTrue(pool.promote("c", "weights"))
            pool.ledger.check()

    def test_ready_block_stays_pinned_while_other_model_is_loading(self):
        a, b, c = self.block("a"), self.block("b"), self.block("c")
        with ModelPool(8, 0) as pool:
            with pool.stage_many_pinned((a, b)) as futures:
                futures[0].result()
                with self.assertRaises(BufferError):
                    pool.stage(c)
                futures[1].result()
                with pool.lease("a", "weights") as resident:
                    self.assertEqual(resident.data, b"1234")
            pool.stage(c).result()

    def test_new_task_reassigns_idle_gpu_without_reloading_ram(self):
        a, b = self.block("a"), self.block("b")
        with ModelPool(8, 4, Device()) as pool:
            with use_tasks(pool, self.tasks(a, b, 5, 1)) as first:
                self.assertEqual(first.placement.actual_gpu, (("a", "weights"),))
                self.assertEqual(first.blocks[("b", "weights")].data, b"1234")
            with use_tasks(pool, self.tasks(a, b, 1, 5)) as second:
                self.assertEqual(second.placement.actual_gpu, (("b", "weights"),))
                self.assertEqual(second.placement.ram_only, (("a", "weights"),))
                self.assertEqual(pool.ledger.used("ram"), 8)

    def test_integrity_failure_releases_pins(self):
        bad = self.block("bad", digest="0" * 64)
        with ModelPool(4, 0) as pool:
            with self.assertRaisesRegex(ValueError, "integrity"):
                with use_tasks(pool, [Task("t", "bad", (Demand(bad, 1),))]):
                    self.fail("unverified block was exposed")
            self.assertEqual(pool.ledger.used("ram"), 0)
            good = self.block("good")
            with use_tasks(pool, [Task("t2", "good", (Demand(good, 1),))]) as session:
                self.assertEqual(session.blocks[("good", "weights")].data, b"1234")

    def test_oversized_batch_does_not_leave_partial_admission(self):
        a, b = self.block("a"), self.block("b")
        with ModelPool(4, 0) as pool:
            with self.assertRaises(BufferError):
                with use_tasks(pool, self.tasks(a, b)):
                    self.fail("oversized batch was admitted")
            self.assertEqual(pool.ledger.used("ram"), 0)


if __name__ == "__main__":
    unittest.main()
