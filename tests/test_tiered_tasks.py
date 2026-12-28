import hashlib
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from time import monotonic

from plasma.multimodel import ModelBlock, ModelPool
from plasma.task_placement import (Demand, Task, plan_tiered_tasks,
                                   use_tasks, use_tiered_tasks)


class Device:
    def __init__(self):
        self.live = set()

    def upload(self, data):
        handle = object()
        self.live.add(handle)
        return handle

    def free(self, handle):
        self.live.remove(handle)


class TieredTaskTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def block(self, model, digest=None):
        data = model.encode("utf-8")[:4].ljust(4, b"_")
        path = self.directory / f"{model}.bin"
        path.write_bytes(data)
        return ModelBlock(model, "weights", str(path), 0, len(data),
                          digest or hashlib.sha256(data).hexdigest())

    @staticmethod
    def tasks(*blocks):
        return [Task(f"task-{block.model}", block.model,
                     (Demand(block, 1.0),)) for block in blocks]

    def test_two_models_fit_across_gpu_with_smaller_ram_buffer(self):
        a, b, c = self.block("chat"), self.block("code"), self.block("third")
        device = Device()
        plan = plan_tiered_tasks(self.tasks(a, b), 4, 8)
        self.assertEqual((plan.steady_ram_bytes, plan.gpu_bytes,
                          plan.transfer_buffer_bytes), (0, 8, 4))
        with ModelPool(4, 8, device) as pool:
            with use_tiered_tasks(pool, self.tasks(a, b)) as session:
                self.assertEqual(session.placement.actual_gpu,
                                 (("chat", "weights"), ("code", "weights")))
                self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                                 (0, 8))
                self.assertTrue(all(resident.data is None and
                                    resident.device_handle in device.live
                                    for resident in session.blocks.values()))
                pool.stage(c, prefer_gpu=False).result()
                with pool.lease("third", "weights") as resident:
                    self.assertEqual(resident.data, b"thir")
                self.assertEqual(pool.ledger.used("ram"), 4)
            pool.ledger.check()
        self.assertFalse(device.live)

    def test_hot_model_switches_tiers_when_only_one_block_fits_gpu(self):
        a, b = self.block("a"), self.block("b")
        device = Device()

        def tasks(a_heat, b_heat):
            return [Task("chat", "a", (Demand(a, a_heat),)),
                    Task("code", "b", (Demand(b, b_heat),))]

        self.assertEqual(tuple(block.model for block in
                               plan_tiered_tasks(tasks(1, 9), 4, 4).gpu_only),
                         ("b",))
        with ModelPool(4, 4, device) as pool:
            for a_heat, b_heat, hot, cold in ((9, 1, "a", "b"),
                                               (1, 9, "b", "a")):
                with use_tiered_tasks(pool, tasks(a_heat, b_heat)) as session:
                    self.assertEqual(session.placement.actual_gpu,
                                     ((hot, "weights"),))
                    self.assertEqual(session.placement.ram_only,
                                     ((cold, "weights"),))
                    self.assertIsNone(session.blocks[(hot, "weights")].data)
                    self.assertIn(session.blocks[(hot, "weights")].device_handle,
                                  device.live)
                    self.assertEqual(session.blocks[(cold, "weights")].data,
                                     cold.encode() + b"___")
                    self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                                     (4, 4))
            pool.ledger.check()
        self.assertFalse(device.live)

    def test_fragmented_gpu_capacity_falls_back_to_feasible_subset(self):
        blocks = []
        for model, size in (("large", 7), ("small_a", 5), ("small_b", 5)):
            data = model.encode("utf-8")[:size].ljust(size, b"_")
            path = self.directory / f"{model}.bin"
            path.write_bytes(data)
            blocks.append(ModelBlock(model, "weights", str(path), 0, size,
                                     hashlib.sha256(data).hexdigest()))
        tasks = self.tasks(*blocks)
        plan = plan_tiered_tasks(tasks, 7, 10)
        self.assertEqual(tuple(block.model for block in plan.gpu_only),
                         ("small_a", "small_b"))
        self.assertEqual(tuple(block.model for block in plan.ram_only),
                         ("large",))
        self.assertEqual((plan.steady_ram_bytes, plan.gpu_bytes), (7, 10))
        device = Device()
        with ModelPool(7, 10, device) as pool:
            with use_tiered_tasks(pool, tasks) as session:
                self.assertEqual(session.placement.actual_gpu,
                                 (("small_a", "weights"),
                                  ("small_b", "weights")))
                self.assertEqual(session.placement.ram_only,
                                 (("large", "weights"),))
                self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                                 (7, 10))
                pool.ledger.check()
        self.assertFalse(device.live)

    def test_no_feasible_subset_is_rejected_without_leaks(self):
        blocks = [self.block(model) for model in ("a", "b", "c")]
        with self.assertRaisesRegex(BufferError, "cannot fit host blocks"):
            plan_tiered_tasks(self.tasks(*blocks), 4, 7)

    def test_small_capacity_grid_agrees_with_independent_subset_oracle(self):
        # Compare feasibility with exhaustive placements, not with the
        # planner's choice order. Chunking makes every positive RAM budget a
        # valid temporary transfer buffer, including GPU-only large blocks.
        for sizes in product(range(1, 5), repeat=3):
            blocks = tuple(ModelBlock(f"m{i}", "weights", "unused", 0, size,
                                      "0" * 64) for i, size in enumerate(sizes))
            tasks = self.tasks(*blocks)
            for ram in range(1, 7):
                for gpu in range(0, 10):
                    feasible = any(
                        sum(size for i, size in enumerate(sizes)
                            if not mask & (1 << i)) <= ram and
                        sum(size for i, size in enumerate(sizes)
                            if mask & (1 << i)) <= gpu
                        for mask in range(1 << len(sizes)))
                    with self.subTest(sizes=sizes, ram=ram, gpu=gpu):
                        if feasible:
                            plan = plan_tiered_tasks(tasks, ram, gpu, chunk_bytes=1)
                            self.assertLessEqual(plan.steady_ram_bytes, ram)
                            self.assertLessEqual(plan.gpu_bytes, gpu)
                            self.assertEqual(plan.steady_ram_bytes + plan.gpu_bytes,
                                             sum(sizes))
                        else:
                            with self.assertRaises(BufferError):
                                plan_tiered_tasks(tasks, ram, gpu, chunk_bytes=1)

    def test_hybrid_three_model_batch_and_gpu_only_eviction(self):
        a, b, c, d = (self.block(name) for name in ("a", "b", "c", "d"))
        device = Device()
        with ModelPool(4, 8, device) as pool:
            with use_tiered_tasks(pool, self.tasks(a, b, c)) as session:
                self.assertEqual(len(session.placement.actual_gpu), 2)
                self.assertEqual(len(session.placement.ram_only), 1)
                self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                                 (4, 8))
            pool.stage(d, prefer_gpu=True).result()
            self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                             (4, 8))
            pool.ledger.check()
            self.assertTrue(all(entry.data is not None or entry.handle is not None
                                for entry in pool._entries.values()))
        self.assertFalse(device.live)

    def test_device_groups_read_two_models_in_parallel_when_ram_allows(self):
        a, b, c = (self.block(name) for name in ("a", "b", "c"))
        barrier = threading.Barrier(2, timeout=3)
        with ModelPool(8, 12, Device(), workers=2) as pool:
            original = pool._loader._read

            def overlapping_read(block):
                if block.path in (a.path, b.path):
                    barrier.wait()
                return original(block)

            pool._loader._read = overlapping_read
            with use_tiered_tasks(pool, self.tasks(a, b, c)) as session:
                self.assertEqual(len(session.placement.actual_gpu), 3)
                self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                                 (0, 12))

    def test_host_and_device_reads_overlap_for_ordinary_blocks(self):
        a, b = self.block("a"), self.block("b")
        barrier = threading.Barrier(2, timeout=3)
        device = Device()
        with ModelPool(8, 4, device, workers=2) as pool:
            original = pool._loader._read

            def overlapping_read(block):
                if block.path in (a.path, b.path):
                    barrier.wait()
                return original(block)

            pool._loader._read = overlapping_read
            tasks = [Task("hot", "a", (Demand(a, 10.0),)),
                     Task("cold", "b", (Demand(b, 1.0),))]
            with use_tiered_tasks(pool, tasks) as session:
                self.assertEqual(session.placement.actual_gpu, (("a", "weights"),))
                self.assertEqual(session.placement.ram_only, (("b", "weights"),))
                self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                                 (4, 4))
            pool.ledger.check()
        self.assertFalse(device.live)

    def test_bad_ordinary_host_read_never_exposes_overlapped_batch(self):
        a = self.block("a")
        b = self.block("b", digest="0" * 64)
        device = Device()
        with ModelPool(8, 4, device, workers=2) as pool:
            tasks = [Task("hot", "a", (Demand(a, 10.0),)),
                     Task("cold", "b", (Demand(b, 1.0),))]
            with self.assertRaisesRegex(ValueError, "integrity"):
                with use_tiered_tasks(pool, tasks):
                    self.fail("unverified host bytes reached the request")
            self.assertTrue(all(entry.pins == 0 for entry in pool._entries.values()))
            self.assertNotIn(("b", "weights"), pool._entries)
            pool.ledger.check()
        self.assertFalse(device.live)

    def test_unrelated_admission_waits_for_all_tiered_phases(self):
        a, b, c = (self.block(name) for name in ("a", "b", "c"))
        second_loading = threading.Event()
        continue_loading = threading.Event()
        batch_ready = threading.Event()
        finish_batch = threading.Event()
        other_started = threading.Event()
        other_admitted = threading.Event()
        with ModelPool(4, 8, Device(), workers=2) as pool:
            original = pool._loader._read

            def paused_read(block):
                if block.path == b.path:
                    second_loading.set()
                    if not continue_loading.wait(3):
                        raise TimeoutError("test did not release second read")
                return original(block)

            pool._loader._read = paused_read

            def first_request():
                with use_tiered_tasks(pool, self.tasks(a, b)) as session:
                    batch_ready.set()
                    if not finish_batch.wait(3):
                        raise TimeoutError("test did not release first request")
                    return session.placement.actual_gpu

            def other_request():
                other_started.set()
                future = pool.stage(c)
                other_admitted.set()
                return future.result(timeout=3)

            with ThreadPoolExecutor(max_workers=2) as workers:
                first = workers.submit(first_request)
                try:
                    self.assertTrue(second_loading.wait(3))
                    second = workers.submit(other_request)
                    self.assertTrue(other_started.wait(3))
                    self.assertFalse(other_admitted.wait(0.15))
                    continue_loading.set()
                    self.assertTrue(batch_ready.wait(3))
                    self.assertEqual(second.result(timeout=3), ("c", "weights"))
                    with pool.lease("c", "weights") as resident:
                        self.assertEqual((resident.data, resident.device_handle),
                                         (b"c___", None))
                    self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                                     (4, 8))
                finally:
                    continue_loading.set()
                    finish_batch.set()
                self.assertEqual(first.result(timeout=3),
                                 (("a", "weights"), ("b", "weights")))

    def test_busy_tiered_request_waits_then_retries_after_release(self):
        a, b, c, d = (self.block(name) for name in ("a", "b", "c", "d"))
        first_ready = threading.Event()
        release_first = threading.Event()
        second_started = threading.Event()
        second_ready = threading.Event()

        with ModelPool(4, 8, Device()) as pool:
            def first_request():
                with use_tiered_tasks(pool, self.tasks(a, b)):
                    first_ready.set()
                    if not release_first.wait(3):
                        raise TimeoutError("test did not release first request")

            def second_request():
                second_started.set()
                with use_tiered_tasks(pool, self.tasks(c, d), wait_timeout=2) as session:
                    second_ready.set()
                    return session.placement.actual_gpu

            with ThreadPoolExecutor(max_workers=2) as workers:
                first = workers.submit(first_request)
                try:
                    self.assertTrue(first_ready.wait(3))
                    second = workers.submit(second_request)
                    self.assertTrue(second_started.wait(3))
                    self.assertFalse(second_ready.wait(0.1))
                    release_first.set()
                    self.assertEqual(second.result(timeout=3),
                                     (("c", "weights"), ("d", "weights")))
                    self.assertTrue(second_ready.is_set())
                finally:
                    release_first.set()
                first.result(timeout=3)
            pool.ledger.check()

    def test_busy_tiered_request_times_out_without_leaking_pins(self):
        a, b, c = (self.block(name) for name in ("a", "b", "c"))
        with ModelPool(4, 8, Device()) as pool:
            with use_tiered_tasks(pool, self.tasks(a, b)):
                with self.assertRaisesRegex(TimeoutError, "admission timed out"):
                    with use_tiered_tasks(pool, self.tasks(c), wait_timeout=0.05):
                        self.fail("busy GPU was accepted")
                self.assertTrue(all(entry.pins == 0
                                    for key, entry in pool._entries.items()
                                    if key == ("c", "weights")))
            pool.ledger.check()

    def test_later_group_failure_waits_for_external_release(self):
        a, c, d = (self.block(name) for name in ("a", "c", "d"))
        with ModelPool(4, 8, Device()) as pool:
            with use_tiered_tasks(pool, self.tasks(a)):
                started = monotonic()
                with self.assertRaisesRegex(TimeoutError, "admission timed out"):
                    with use_tiered_tasks(pool, self.tasks(c, d),
                                          wait_timeout=0.07):
                        self.fail("second device group displaced a pinned model")
                self.assertGreaterEqual(monotonic() - started, 0.06)
                pool.ledger.check()
            with use_tiered_tasks(pool, self.tasks(c, d)) as session:
                self.assertEqual(len(session.placement.actual_gpu), 2)

    def test_existing_ram_lease_cannot_be_discarded(self):
        a = self.block("a")
        with ModelPool(4, 4, Device()) as pool:
            pool.stage(a).result()
            with pool.lease("a", "weights") as resident:
                with self.assertRaisesRegex(BufferError, "active lease"):
                    with use_tiered_tasks(pool, self.tasks(a)):
                        self.fail("offloaded RAM while another reader held it")
                self.assertEqual(resident.data, b"a___")
                self.assertEqual(pool.ledger.used("ram"), 4)

    def test_failed_upload_and_bad_digest_preserve_accounting(self):
        class BadDevice(Device):
            def upload(self, data):
                raise OSError("transfer failed")

        a = self.block("a")
        bad = self.block("bad", digest="0" * 64)
        with ModelPool(4, 4, BadDevice()) as pool:
            with self.assertRaisesRegex(OSError, "transfer failed"):
                with use_tiered_tasks(pool, self.tasks(a)):
                    self.fail("failed upload was exposed")
            self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                             (0, 0))
            pool.stage(a, prefer_gpu=False).result(timeout=3)
        with ModelPool(4, 4, Device()) as pool:
            with self.assertRaisesRegex(ValueError, "integrity"):
                with use_tiered_tasks(pool, self.tasks(bad)):
                    self.fail("corrupt block was exposed")
            self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                             (0, 0))
            pool.stage(a, prefer_gpu=False).result(timeout=3)

    def test_host_required_api_rejects_gpu_only_and_limits_are_explicit(self):
        a, b = self.block("a"), self.block("b")
        with self.assertRaisesRegex(BufferError, "transfer budget"):
            plan_tiered_tasks(self.tasks(a, b), 3, 8)
        with ModelPool(4, 8, Device()) as pool:
            with use_tiered_tasks(pool, self.tasks(a, b)):
                pass
            with self.assertRaisesRegex(BufferError, "RAM budget"):
                with use_tasks(pool, self.tasks(a, b)):
                    self.fail("host-only batch cannot fit")
            with self.assertRaisesRegex(BufferError, "host copy"):
                with use_tasks(pool, self.tasks(a)):
                    self.fail("device-only bytes were exposed as RAM")
            with use_tiered_tasks(pool, self.tasks(a, b)) as second:
                self.assertEqual(len(second.placement.actual_gpu), 2)
        with ModelPool(4, 8) as pool:
            with self.assertRaisesRegex(RuntimeError, "adapter"):
                with use_tiered_tasks(pool, self.tasks(a)):
                    self.fail("missing device adapter was accepted")


if __name__ == "__main__":
    unittest.main()
