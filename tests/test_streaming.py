"""Multi-model window staging under an overcommitted total footprint."""

import hashlib
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from plasma.multimodel import ModelBlock, ModelPool
from plasma.streaming import ModelSequence, stream_model_windows
from plasma.task_placement import Demand


class Device:
    def __init__(self):
        self.live = {}

    def upload(self, data):
        handle = object()
        self.live[handle] = data
        return handle

    def free(self, handle):
        del self.live[handle]


class StreamingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def block(self, model, number, *, size=4, corrupt=False):
        data = (model + str(number)).encode().ljust(size, b"_")
        path = self.directory / f"{model}-{number}.bin"
        path.write_bytes(data)
        return ModelBlock(model, f"step-{number}", str(path), 0, size,
                          "0" * 64 if corrupt else hashlib.sha256(data).hexdigest())

    @staticmethod
    def sequences(blocks_a, blocks_b):
        return (ModelSequence("a", tuple((Demand(block, 10.0 if i != 1 else 1.0),)
                                         for i, block in enumerate(blocks_a))),
                ModelSequence("b", tuple((Demand(block, 1.0 if i != 1 else 10.0),)
                                         for i, block in enumerate(blocks_b))))

    def test_two_models_stream_three_windows_with_less_than_total_ram_vram(self):
        a = tuple(self.block("a", i) for i in range(3))
        b = tuple(self.block("b", i) for i in range(3))
        device = Device()
        observed = []
        with ModelPool(4, 4, device) as pool:
            with stream_model_windows(pool, self.sequences(a, b)) as windows:
                for window in windows:
                    i = window.index
                    hot = "b" if i == 1 else "a"
                    self.assertEqual(window.session.placement.actual_gpu,
                                     ((hot, f"step-{i}"),))
                    self.assertEqual(len(window.session.blocks), 2)
                    for model in ("a", "b"):
                        resident = window.session.blocks[(model, f"step-{i}")]
                        actual = (device.live[resident.device_handle]
                                  if model == hot else resident.data)
                        self.assertEqual(actual, (model + str(i)).encode().ljust(4, b"_"))
                    self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                                     (4, 4))
                    observed.append(i)
            self.assertEqual(observed, [0, 1, 2])
            self.assertTrue(all(entry.pins == 0 for entry in pool._entries.values()))
            pool.ledger.check()
        self.assertFalse(device.live)

    def test_early_exit_closes_current_lease(self):
        a = (self.block("a", 0), self.block("a", 1))
        b = (self.block("b", 0), self.block("b", 1))
        device = Device()
        with ModelPool(4, 4, device) as pool:
            with stream_model_windows(pool, self.sequences(a, b)) as windows:
                next(windows)
                self.assertTrue(any(entry.pins for entry in pool._entries.values()))
            self.assertTrue(all(entry.pins == 0 for entry in pool._entries.values()))
            pool.ledger.check()
        self.assertFalse(device.live)

    def test_later_impossible_window_is_rejected_before_first_read(self):
        a = (self.block("a", 0), self.block("a", 1, size=9))
        b = (self.block("b", 0), self.block("b", 1))
        with ModelPool(4, 4, Device()) as pool:
            with self.assertRaises(BufferError):
                with stream_model_windows(pool, self.sequences(a, b)):
                    self.fail("impossible later window was admitted")
            self.assertFalse(pool._entries)

    def test_missing_device_is_rejected_before_first_read(self):
        a = (self.block("a", 0),)
        b = (self.block("b", 0),)
        with ModelPool(4, 4) as pool:
            with self.assertRaisesRegex(RuntimeError, "device adapter"):
                with stream_model_windows(pool, self.sequences(a, b)):
                    self.fail("missing GPU adapter was accepted")
            self.assertFalse(pool._entries)

    def test_corrupt_later_window_releases_active_leases(self):
        a = (self.block("a", 0), self.block("a", 1))
        b = (self.block("b", 0), self.block("b", 1, corrupt=True))
        device = Device()
        with ModelPool(4, 4, device) as pool:
            with self.assertRaisesRegex(ValueError, "integrity"):
                with stream_model_windows(pool, self.sequences(a, b)) as windows:
                    next(windows)
                    next(windows)
            self.assertTrue(all(entry.pins == 0 for entry in pool._entries.values()))
            pool.ledger.check()
        self.assertFalse(device.live)

    def test_next_two_model_reads_start_before_current_window_releases(self):
        a = (self.block("a", 0), self.block("a", 1))
        b = (self.block("b", 0), self.block("b", 1))
        next_started = threading.Event()
        continue_next = threading.Event()
        device = Device()
        with ModelPool(16, 4, device, workers=2) as pool:
            original = pool._loader._read

            def paused_next_read(block):
                if block.path in (a[1].path, b[1].path):
                    next_started.set()
                    if not continue_next.wait(3):
                        raise TimeoutError("test did not release lookahead")
                return original(block)

            pool._loader._read = paused_next_read
            try:
                with stream_model_windows(pool, self.sequences(a, b)) as windows:
                    first = next(windows)
                    self.assertTrue(next_started.wait(3))
                    self.assertEqual(first.index, 0)
                    self.assertTrue(all(pool._entries[(model, "step-0")].pins
                                        for model in ("a", "b")))
                    continue_next.set()
                    second = next(windows)
                    self.assertEqual((second.index, second.prefetched_blocks), (1, 2))
                    self.assertEqual(len(second.session.blocks), 2)
            finally:
                continue_next.set()
            self.assertTrue(all(entry.pins == 0 for entry in pool._entries.values()))
            pool.ledger.check()
        self.assertFalse(device.live)

    def test_failed_lookahead_does_not_expose_next_window(self):
        a = (self.block("a", 0), self.block("a", 1))
        b = (self.block("b", 0), self.block("b", 1, corrupt=True))
        device = Device()
        with ModelPool(16, 4, device) as pool:
            with self.assertRaisesRegex(ValueError, "integrity"):
                with stream_model_windows(pool, self.sequences(a, b)) as windows:
                    first = next(windows)
                    self.assertEqual(first.index, 0)
                    next(windows)
            self.assertTrue(all(entry.pins == 0 for entry in pool._entries.values()))
            pool.ledger.check()
        self.assertFalse(device.live)

    def test_waiting_prefetch_does_not_lock_unrelated_admission(self):
        a = (self.block("a", 0), self.block("a", 1))
        b = (self.block("b", 0), self.block("b", 1))
        third = self.block("c", 0)
        started = threading.Event()
        release = threading.Event()
        with ModelPool(24, 4, Device(), workers=2) as pool:
            original = pool._loader._read

            def paused(block):
                if block.path in (a[1].path, b[1].path):
                    started.set()
                    if not release.wait(3):
                        raise TimeoutError("test did not release lookahead")
                return original(block)

            pool._loader._read = paused
            try:
                with stream_model_windows(pool, self.sequences(a, b)) as windows:
                    next(windows)
                    self.assertTrue(started.wait(3))
                    with ThreadPoolExecutor(max_workers=2) as workers:
                        advancing = workers.submit(next, windows)
                        admitted = workers.submit(pool.stage, third, False)
                        queued = admitted.result(timeout=1)
                        self.assertFalse(advancing.done())
                        release.set()
                        self.assertEqual(advancing.result(timeout=3).prefetched_blocks, 2)
                        queued.result(timeout=3)
            finally:
                release.set()
            pool.ledger.check()

    def test_idle_host_cache_reclaimed_for_later_two_model_windows(self):
        a = tuple(self.block("a", i) for i in range(6))
        b = tuple(self.block("b", i) for i in range(6))
        device = Device()
        with ModelPool(16, 4, device, workers=2) as pool:
            with stream_model_windows(pool, self.sequences(a, b)) as windows:
                seen = []
                for window in windows:
                    seen.append(window.prefetched_blocks)
                    self.assertTrue(all(pool._entries[(model, f"step-{window.index}")].pins
                                        for model in ("a", "b")))
                    pool.ledger.check()
            self.assertEqual(seen, [0, 2, 2, 2, 2, 2])
            self.assertTrue(all(entry.pins == 0 for entry in pool._entries.values()))
        self.assertFalse(device.live)

    def test_speculation_does_not_evict_idle_gpu_copy(self):
        cached = self.block("c", 0)
        active = self.block("a", 0)
        next_block = self.block("b", 0)
        device = Device()
        with ModelPool(8, 8, device) as pool:
            pool.stage(cached, prefer_gpu=True).result()
            pool.stage(active, prefer_gpu=False).result()
            with pool.lease("a", "step-0"):
                with self.assertRaises(BufferError):
                    with pool.stage_many_pinned((next_block,), speculative=True):
                        self.fail("speculation displaced protected memory")
                with pool.lease("c", "step-0") as resident:
                    self.assertIsNotNone(resident.device_handle)
                self.assertNotIn(("b", "step-0"), pool._entries)
                pool.ledger.check()
        self.assertFalse(device.live)

    def test_speculation_reuses_requested_gpu_copy_without_dropping_it(self):
        cached = self.block("b", 0)
        active = self.block("a", 0)
        device = Device()
        with ModelPool(8, 8, device) as pool:
            pool.stage(cached, prefer_gpu=True).result()
            pool.stage(active, prefer_gpu=False).result()
            with pool.lease("a", "step-0"):
                with pool.stage_many_pinned((cached,), speculative=True) as pending:
                    pending[0].result()
                    with pool.lease("b", "step-0") as resident:
                        self.assertIsNotNone(resident.device_handle)
                        self.assertIsNotNone(resident.data)
                    self.assertEqual(pool.ledger.used("gpu"), 4)
                pool.ledger.check()
        self.assertFalse(device.live)


if __name__ == "__main__":
    unittest.main()
