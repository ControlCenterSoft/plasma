import hashlib
import tempfile
import unittest
from pathlib import Path
from threading import Barrier, Event, Lock

from plasma.multimodel import ModelBlock, ModelPool
from plasma.task_placement import (Demand, Task, plan_tiered_tasks,
                                   use_tiered_tasks)


class ChunkDevice:
    def __init__(self):
        self.live = {}
        self.writes = []
        self.fail_on_write = None
        self.on_write = None

    def allocate(self, size):
        handle = object()
        self.live[handle] = bytearray(size)
        return handle

    def write_chunk(self, handle, offset, data):
        if self.fail_on_write == len(self.writes) + 1:
            raise OSError("chunk transfer failed")
        self.live[handle][offset:offset + len(data)] = data
        self.writes.append((offset, len(data)))
        if self.on_write:
            self.on_write()

    def upload(self, data):
        handle = self.allocate(len(data))
        self.write_chunk(handle, 0, data)
        return handle

    def free(self, handle):
        del self.live[handle]


class PhysicalBudgetDevice(ChunkDevice):
    def __init__(self, total, external=0):
        super().__init__()
        self.total, self.external = total, external

    def memory_info(self):
        return (self.total - self.external -
                sum(len(data) for data in self.live.values()), self.total)

    def allocate(self, size):
        if self.memory_info()[0] < size:
            raise MemoryError("simulated device has no physical room")
        return super().allocate(size)


class StreamedTransferTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def block(self, model, data, digest=None, declared_size=None):
        path = self.directory / f"{model}.bin"
        path.write_bytes(data)
        return ModelBlock(model, "weights", str(path), 0,
                          declared_size or len(data),
                          digest or hashlib.sha256(data).hexdigest())

    @staticmethod
    def tasks(*blocks):
        return [Task(f"task-{block.model}", block.model, (Demand(block, 1.0),))
                for block in blocks]

    def test_two_large_blocks_share_gpu_with_one_small_ram_chunk(self):
        a = self.block("chat", b"abcdefghijkl")
        b = self.block("code", b"0123456789AB")
        device = ChunkDevice()
        peak_ram = 0
        with ModelPool(4, 24, device) as pool:
            def measure():
                nonlocal peak_ram
                peak_ram = max(peak_ram, pool.ledger.used("ram"))

            device.on_write = measure
            plan = plan_tiered_tasks(self.tasks(a, b), 4, 24, chunk_bytes=4)
            self.assertEqual((plan.steady_ram_bytes, plan.gpu_bytes,
                              plan.transfer_buffer_bytes), (0, 24, 4))
            with use_tiered_tasks(pool, self.tasks(a, b), chunk_bytes=4) as session:
                self.assertEqual(peak_ram, 4)
                self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                                 (0, 24))
                self.assertEqual(bytes(device.live[session.blocks[("chat", "weights")].device_handle]),
                                 b"abcdefghijkl")
                self.assertEqual(bytes(device.live[session.blocks[("code", "weights")].device_handle]),
                                 b"0123456789AB")
                self.assertTrue(all(resident.data is None
                                    for resident in session.blocks.values()))
            with use_tiered_tasks(pool, self.tasks(a, b), chunk_bytes=4) as reused:
                self.assertEqual(len(reused.placement.actual_gpu), 2)
                # Both workers reserve 2 bytes from the shared 4-byte cap.
                # Reuse performs no additional device writes.
                self.assertEqual(len(device.writes), 12)
            pool.ledger.check()
        self.assertFalse(device.live)

    def test_two_large_blocks_transfer_concurrently_under_shared_ram_cap(self):
        a = self.block("chat", b"abcdefghijkl")
        b = self.block("code", b"0123456789AB")
        device = ChunkDevice()
        barrier = Barrier(2, timeout=3)
        measure_lock = Lock()
        first_writes = 0
        peak_ram = 0
        with ModelPool(4, 24, device, workers=2) as pool:
            def meet_on_first_chunk():
                nonlocal first_writes, peak_ram
                with measure_lock:
                    peak_ram = max(peak_ram, pool.ledger.used("ram"))
                    first_writes += 1
                    first = first_writes <= 2
                if first:
                    barrier.wait()

            device.on_write = meet_on_first_chunk
            with use_tiered_tasks(pool, self.tasks(a, b), chunk_bytes=4) as session:
                self.assertEqual(peak_ram, 4)
                self.assertEqual(pool.ledger.used("ram"), 0)
                self.assertEqual(len(session.placement.actual_gpu), 2)
                self.assertEqual(bytes(device.live[session.blocks[("chat", "weights")].device_handle]),
                                 b"abcdefghijkl")
                self.assertEqual(bytes(device.live[session.blocks[("code", "weights")].device_handle]),
                                 b"0123456789AB")
            pool.ledger.check()

    def test_group_integrity_or_copy_failure_rolls_back_both_blocks(self):
        good = self.block("good", b"abcdefghijkl")
        corrupt = self.block("corrupt", b"0123456789AB", digest="0" * 64)
        for error, bad in ((ValueError, corrupt), (OSError,
                            self.block("second", b"0123456789AB"))):
            device = ChunkDevice()
            if error is OSError:
                device.fail_on_write = 2
            with ModelPool(4, 24, device, workers=2) as pool:
                with self.assertRaises(error):
                    with use_tiered_tasks(pool, self.tasks(good, bad), chunk_bytes=4):
                        self.fail("partially verified group was exposed")
                self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                                 (0, 0))
                self.assertFalse(pool._entries)
                self.assertFalse(device.live)
                pool.ledger.check()

    def test_device_telemetry_counts_pending_parallel_allocations(self):
        a = self.block("chat", b"abcdefghijkl")
        b = self.block("code", b"0123456789AB")
        device = PhysicalBudgetDevice(total=24, external=4)
        with ModelPool(4, 24, device, workers=2,
                       gpu_headroom_bytes=2) as pool:
            with self.assertRaisesRegex(BufferError, "GPU budget"):
                with use_tiered_tasks(pool, self.tasks(a, b), chunk_bytes=4):
                    self.fail("logical space bypassed physical admission")
            self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                             (0, 0))
            self.assertFalse(pool._entries)
            self.assertFalse(device.live)
            pool.ledger.check()

    def test_idle_device_copy_is_evicted_when_physical_vram_is_low(self):
        a = self.block("chat", b"abcdefghijkl")
        b = self.block("code", b"0123456789AB")
        device = PhysicalBudgetDevice(total=20)
        with ModelPool(4, 24, device, gpu_headroom_bytes=2) as pool:
            with pool.stage_streamed_device_only(a, 4):
                pass
            self.assertEqual(device.memory_info()[0], 8)
            with pool.stage_streamed_device_only(b, 4) as resident:
                self.assertEqual(bytes(device.live[resident.device_handle]),
                                 b"0123456789AB")
                self.assertNotIn(("chat", "weights"), pool._entries)
            self.assertEqual(pool.ledger.used("gpu"), 12)
            pool.ledger.check()
        self.assertFalse(device.live)

    def test_physical_vram_shortage_preserves_active_device_lease(self):
        a = self.block("chat", b"abcdefghijkl")
        b = self.block("code", b"0123456789AB")
        device = PhysicalBudgetDevice(total=20)
        with ModelPool(4, 24, device, gpu_headroom_bytes=2) as pool:
            with pool.stage_streamed_device_only(a, 4) as active:
                with self.assertRaisesRegex(BufferError, "GPU budget"):
                    with pool.stage_streamed_device_only(b, 4):
                        self.fail("active device allocation was evicted")
                self.assertIn(active.device_handle, device.live)
                self.assertEqual(pool.ledger.used("gpu"), 12)
                self.assertNotIn(("code", "weights"), pool._entries)
            pool.ledger.check()

    def test_bad_device_telemetry_releases_host_reservation(self):
        block = self.block("chat", b"abcd")

        class BadTelemetry(ChunkDevice):
            def memory_info(self):
                return -1, 10

        with ModelPool(4, 4, BadTelemetry()) as pool:
            with self.assertRaisesRegex(RuntimeError, "telemetry"):
                pool.stage(block)
            self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                             (0, 0))
            self.assertFalse(pool._entries)

        with self.assertRaisesRegex(ValueError, "requires device memory telemetry"):
            ModelPool(4, 4, ChunkDevice(), gpu_headroom_bytes=2)

    def test_busy_host_lease_rejects_group_without_losing_cached_copy(self):
        host = self.block("host", b"abc")
        a = self.block("chat", b"abcdefghijkl")
        b = self.block("code", b"0123456789AB")
        device = ChunkDevice()
        with ModelPool(4, 24, device, workers=2) as pool:
            pool.stage(host, prefer_gpu=False).result()
            with pool.lease("host", "weights") as resident:
                self.assertEqual(resident.data, b"abc")
                with self.assertRaisesRegex(BufferError, "RAM chunk budget"):
                    with use_tiered_tasks(pool, self.tasks(a, b), chunk_bytes=4):
                        self.fail("transfer exceeded the active host lease")
                self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                                 (3, 0))
                self.assertEqual(set(pool._entries), {("host", "weights")})
                self.assertFalse(device.live)
                pool.ledger.check()

    def test_group_adapts_to_ram_held_by_another_lease(self):
        host = self.block("host", b"x")
        a = self.block("chat", b"abcdefghijkl")
        b = self.block("code", b"0123456789AB")
        device = ChunkDevice()
        peak_ram = 0
        with ModelPool(4, 24, device, workers=2) as pool:
            pool.stage(host, prefer_gpu=False).result()
            with pool.lease("host", "weights"):
                def measure():
                    nonlocal peak_ram
                    peak_ram = max(peak_ram, pool.ledger.used("ram"))

                device.on_write = measure
                with use_tiered_tasks(pool, self.tasks(a, b), chunk_bytes=4) as session:
                    self.assertEqual(len(session.placement.actual_gpu), 2)
                    self.assertLessEqual(peak_ram, 4)
                    self.assertEqual(pool.ledger.used("ram"), 1)
                    self.assertEqual(bytes(device.live[session.blocks[("chat", "weights")].device_handle]),
                                     b"abcdefghijkl")
                pool.ledger.check()

    def test_host_read_overlaps_oversized_gpu_stream_when_ram_has_headroom(self):
        big = self.block("chat", b"abcdefghijkl")
        host = self.block("code", b"xy")
        device = ChunkDevice()
        barrier = Barrier(2, timeout=3)
        peak_ram = 0
        with ModelPool(8, 12, device, workers=2) as pool:
            original = pool._loader._read

            def meet_at_host_read(block):
                if block.path == host.path:
                    barrier.wait()
                return original(block)

            def meet_at_device_write():
                nonlocal peak_ram
                peak_ram = max(peak_ram, pool.ledger.used("ram"))
                if len(device.writes) == 1:
                    barrier.wait()

            pool._loader._read = meet_at_host_read
            device.on_write = meet_at_device_write
            with use_tiered_tasks(pool, self.tasks(big, host), chunk_bytes=4) as session:
                self.assertEqual(session.blocks[("code", "weights")].data, b"xy")
                self.assertIsNone(session.blocks[("chat", "weights")].data)
                self.assertLessEqual(peak_ram, 8)
                self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                                 (2, 12))
            pool.ledger.check()

    def test_host_read_waits_when_no_transfer_headroom_remains(self):
        big = self.block("chat", b"abcdefghijkl")
        host = self.block("code", b"wxyz")
        device = ChunkDevice()
        device_started = Event()
        with ModelPool(4, 12, device, workers=2) as pool:
            original = pool._loader._read

            def read_after_device(block):
                if block.path == host.path and not device_started.is_set():
                    raise AssertionError("host read started without RAM headroom")
                return original(block)

            pool._loader._read = read_after_device
            device.on_write = device_started.set
            with use_tiered_tasks(pool, self.tasks(big, host), chunk_bytes=4) as session:
                self.assertEqual(session.blocks[("code", "weights")].data, b"wxyz")
                self.assertEqual(len(session.placement.actual_gpu), 1)
            pool.ledger.check()

    def test_existing_ram_lease_selects_sequential_fallback(self):
        a = self.block("chat", b"abcdefghijkl")
        b = self.block("code", b"0123456789AB")
        host = self.block("tools", b"xy")
        active = self.block("active", b"12345")
        device = ChunkDevice()
        device_started = Event()
        with ModelPool(8, 24, device, workers=2) as pool:
            pool.stage(active, prefer_gpu=False).result()
            original = pool._loader._read

            def read_after_device(block):
                if block.path == host.path and not device_started.is_set():
                    raise AssertionError("host read displaced active transfer RAM")
                return original(block)

            pool._loader._read = read_after_device
            device.on_write = device_started.set
            with pool.lease("active", "weights"):
                with use_tiered_tasks(pool, self.tasks(a, b, host),
                                      chunk_bytes=4) as session:
                    self.assertEqual(len(session.placement.actual_gpu), 2)
                    self.assertEqual(session.blocks[("tools", "weights")].data, b"xy")
                    self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                                     (7, 24))
            pool.ledger.check()

    def test_bad_overlapped_host_block_never_reaches_request(self):
        big = self.block("chat", b"abcdefghijkl")
        bad_host = self.block("code", b"xy", digest="0" * 64)
        device = ChunkDevice()
        with ModelPool(8, 12, device, workers=2) as pool:
            with self.assertRaisesRegex(ValueError, "integrity"):
                with use_tiered_tasks(pool, self.tasks(big, bad_host), chunk_bytes=4):
                    self.fail("failed host block reached the caller")
            self.assertNotIn(("code", "weights"), pool._entries)
            self.assertTrue(all(entry.pins == 0 for entry in pool._entries.values()))
            pool.ledger.check()
        self.assertFalse(device.live)

    def test_oversized_block_must_use_gpu_before_hotter_small_block(self):
        big = self.block("big", b"abcdefghijkl")
        small = self.block("small", b"1234")
        plan = plan_tiered_tasks(self.tasks(big, small), 4, 12, chunk_bytes=4)
        self.assertEqual((tuple(block.model for block in plan.gpu_only),
                          tuple(block.model for block in plan.ram_only)),
                         (("big",), ("small",)))
        device = ChunkDevice()
        with ModelPool(4, 12, device) as pool:
            with use_tiered_tasks(pool, self.tasks(big, small), chunk_bytes=4) as session:
                self.assertIsNone(session.blocks[("big", "weights")].data)
                self.assertEqual(session.blocks[("small", "weights")].data, b"1234")

    def test_bad_digest_short_read_and_copy_error_release_all_resources(self):
        good = self.block("good", b"abcdefghijkl")
        corrupt = self.block("corrupt", b"abcdefghijkl", digest="0" * 64)
        truncated = self.block("truncated", b"abc", declared_size=12)
        for block, expected in ((corrupt, ValueError), (truncated, EOFError)):
            device = ChunkDevice()
            with ModelPool(4, 12, device) as pool:
                with self.assertRaises(expected):
                    with pool.stage_streamed_device_only(block, 4):
                        self.fail("unverified GPU bytes were exposed")
                self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                                 (0, 0))
                self.assertFalse(pool._entries)
                self.assertFalse(device.live)
        device = ChunkDevice()
        device.fail_on_write = 2
        with ModelPool(4, 12, device) as pool:
            with self.assertRaisesRegex(OSError, "transfer failed"):
                with use_tiered_tasks(pool, self.tasks(good), chunk_bytes=4):
                    self.fail("failed GPU copy was exposed")
            self.assertEqual((pool.ledger.used("ram"), pool.ledger.used("gpu")),
                             (0, 0))
            self.assertFalse(device.live)

    def test_chunk_limits_and_device_capability_are_explicit(self):
        block = self.block("large", b"abcdefghijkl")
        with self.assertRaisesRegex(BufferError, "transfer budget"):
            plan_tiered_tasks(self.tasks(block), 4, 12)
        with self.assertRaises(ValueError):
            plan_tiered_tasks(self.tasks(block), 4, 12, chunk_bytes=5)
        with ModelPool(4, 12, object()) as pool:
            with self.assertRaisesRegex(RuntimeError, "chunk upload"):
                with use_tiered_tasks(pool, self.tasks(block), chunk_bytes=4):
                    self.fail("unsupported adapter was accepted")


if __name__ == "__main__":
    unittest.main()
