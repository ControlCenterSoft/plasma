import hashlib
import tempfile
import threading
import unittest
from pathlib import Path

from plasma.multimodel import ModelBlock, ModelPool
from plasma.task_placement import Demand, Task, plan_tasks, prepare_tasks


class Device:
    def __init__(self):
        self.live = set()

    def upload(self, data):
        handle = object()
        self.live.add(handle)
        return handle

    def free(self, handle):
        self.live.remove(handle)


class TaskPlacementTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def block(self, model, name, data=b"1234"):
        path = Path(self.directory.name) / f"{model}-{name}.bin"
        path.write_bytes(data)
        return ModelBlock(model, name, str(path), 0, len(data),
                          hashlib.sha256(data).hexdigest())

    def tasks(self, a, b, first_heat=1, second_heat=1):
        return [Task("chat", "a", (Demand(a, first_heat),)),
                Task("code", "b", (Demand(b, second_heat),))]

    def test_equal_fair_share_when_both_models_fit_gpu(self):
        a = self.block("a", "weights")
        b = self.block("b", "weights")
        plan = plan_tasks(self.tasks(a, b), 8, 8)
        self.assertEqual(plan.preferred_gpu, (("a", "weights"), ("b", "weights")))
        self.assertEqual((plan.required_ram_bytes, plan.planned_gpu_bytes), (8, 8))
        with ModelPool(8, 8, Device()) as pool:
            result = prepare_tasks(pool, self.tasks(a, b)).wait()
            self.assertEqual(result.actual_gpu, plan.preferred_gpu)
            self.assertFalse(result.ram_only)

    def test_task_change_moves_gpu_to_more_useful_model(self):
        a = self.block("a", "weights")
        b = self.block("b", "weights")
        with ModelPool(8, 4, Device()) as pool:
            first = prepare_tasks(pool, self.tasks(a, b, 5, 1)).wait()
            self.assertEqual(first.actual_gpu, (("a", "weights"),))
            second = prepare_tasks(pool, self.tasks(a, b, 1, 5)).wait()
            self.assertEqual(second.actual_gpu, (("b", "weights"),))
            self.assertEqual(second.ram_only, (("a", "weights"),))
            pool.ledger.check()

    def test_lease_keeps_active_model_on_gpu_and_reports_fallback(self):
        a = self.block("a", "weights")
        b = self.block("b", "weights")
        with ModelPool(8, 4, Device()) as pool:
            prepare_tasks(pool, self.tasks(a, b, 5, 1)).wait()
            with pool.lease("a", "weights") as resident:
                first_handle = resident.device_handle
                second = prepare_tasks(pool, self.tasks(a, b, 1, 5)).wait()
                self.assertEqual(second.preferred_gpu, (("b", "weights"),))
                self.assertEqual(second.actual_gpu, (("a", "weights"),))
                self.assertEqual(second.ram_only, (("b", "weights"),))
                self.assertIn(first_handle, pool._device.live)

    def test_two_models_read_in_parallel(self):
        a = self.block("a", "weights")
        b = self.block("b", "weights")
        barrier = threading.Barrier(2, timeout=3)
        with ModelPool(8, 0) as pool:
            original = pool._loader._read

            def waiting_read(block):
                barrier.wait()
                return original(block)

            pool._loader._read = waiting_read
            ready = prepare_tasks(pool, self.tasks(a, b))
            self.assertEqual(ready.wait(timeout=5).ram_only,
                             (("a", "weights"), ("b", "weights")))

    def test_cannot_partially_admit_oversized_simultaneous_models(self):
        a = self.block("a", "weights")
        b = self.block("b", "weights")
        with ModelPool(4, 4, Device()) as pool:
            with self.assertRaises(BufferError):
                prepare_tasks(pool, self.tasks(a, b))
            self.assertEqual(pool.ledger.used("ram"), 0)

    def test_invalid_and_conflicting_task_demands(self):
        a = self.block("a", "weights")
        bad = self.block("a", "weights", data=b"abcd")
        b = self.block("b", "weights")
        for bad_tasks in (
            [Task("x", "a", (Demand(b, 1),))],
            [Task("x", "a", (Demand(a, float("nan")),))],
            [Task("x", "a", (Demand(a, 1), Demand(a, 1)))],
            [Task("x", "a", (Demand(a, 1),)), Task("x", "a", (Demand(a, 1),))],
            [Task("x", "a", (Demand(a, 1),)), Task("y", "a", (Demand(bad, 1),))],
        ):
            with self.subTest(tasks=bad_tasks), self.assertRaises(ValueError):
                plan_tasks(bad_tasks, 8, 8)


if __name__ == "__main__":
    unittest.main()
