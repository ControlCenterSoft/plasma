"""Concurrent, bounded staging of independently verified model weight blocks.

This module moves real file bytes into RAM. A caller-supplied device adapter
may copy them to device memory. It does not execute a language model.
"""

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import hmac
from threading import Condition, Event, RLock, local
from typing import Protocol

from .residency import ResidencyLedger
from .storage import Block, StorageLoader


class DeviceAdapter(Protocol):
    def upload(self, data: bytes) -> object: ...
    def free(self, handle: object) -> None: ...


@dataclass(frozen=True)
class ModelBlock:
    model: str
    name: str
    path: str
    offset: int
    size: int
    sha256_hex: str


@dataclass(frozen=True)
class Resident:
    data: bytes | None
    device_handle: object | None


@dataclass
class _Entry:
    block: ModelBlock
    future: Future[tuple[str, str]]
    gpu_reserved: bool
    data: bytes | None = None
    handle: object | None = None
    pins: int = 0


class ModelPool:
    """Prepare several models concurrently without exceeding logical budgets.

    File reads share a bounded worker pool. The adapter is responsible for
    reporting successful transfers only after the device copy has completed.
    Callers must hold a lease whenever they use returned data or handles.
    """

    def __init__(self, ram_bytes: int, gpu_bytes: int, device: DeviceAdapter | None = None,
                 workers: int = 2, gpu_headroom_bytes: int = 0):
        if type(workers) is not int or workers < 1:
            raise ValueError("workers must be positive")
        if type(gpu_headroom_bytes) is not int or gpu_headroom_bytes < 0:
            raise ValueError("invalid GPU headroom")
        if gpu_headroom_bytes and not callable(getattr(device, "memory_info", None)):
            raise ValueError("GPU headroom requires device memory telemetry")
        self.ledger = ResidencyLedger(gpu_bytes, ram_bytes)
        self._device = device
        self._gpu_headroom_bytes = gpu_headroom_bytes
        self._loader = StorageLoader(workers, ram_bytes if ram_bytes > 0 else 1)
        self._workers = ThreadPoolExecutor(max_workers=workers)
        self.workers = workers
        self._entries: OrderedDict[tuple[str, str], _Entry] = OrderedDict()
        # Serialize new admissions while a tiered request performs several
        # staging phases. Workers only need _lock, so I/O can finish while
        # the admission lock is held by the coordinating thread.
        self._admission = RLock()
        self._admission_state = local()
        self._lock = RLock()
        self._capacity_change = Condition()
        self._capacity_epoch = 0
        self._closed = False

    @contextmanager
    def admission(self):
        """Keep other new admissions out of a multi-phase staging operation.

        Hold only while preparing and leasing blocks, never while a caller
        performs inference. Existing in-flight reservations remain valid.
        """
        with self._admission:
            self._admission_state.depth = getattr(self._admission_state, "depth", 0) + 1
            try:
                yield
            finally:
                self._admission_state.depth -= 1

    def capacity_epoch(self) -> int:
        with self._capacity_change:
            return self._capacity_epoch

    def wait_for_capacity_change(self, epoch: int, timeout: float | None) -> bool:
        """Wake after a lease/release changes capacity, or on timeout."""
        with self._capacity_change:
            return self._capacity_change.wait_for(
                lambda: self._capacity_epoch != epoch, timeout=timeout)

    def _signal_capacity_change(self) -> None:
        # A failed tiered attempt may release its own short-lived pins.
        # That must not wake its own retry loop before another request frees
        # capacity. The outer request lease signals after admission exits.
        if getattr(self._admission_state, "depth", 0):
            return
        with self._capacity_change:
            self._capacity_epoch += 1
            self._capacity_change.notify_all()

    @staticmethod
    def _validate(block: ModelBlock) -> None:
        if (not block.model or not block.name or not block.path or block.offset < 0
                or block.size <= 0 or len(block.sha256_hex) != 64
                or any(c not in "0123456789abcdef" for c in block.sha256_hex)):
            raise ValueError("invalid model block metadata")

    @staticmethod
    def _key(block: ModelBlock) -> tuple[str, str]:
        return (block.model, block.name)

    @staticmethod
    def _ledger_key(block: ModelBlock, tier: str) -> str:
        return f"{tier}:{len(block.model)}:{block.model}:{block.name}"

    def _remove(self, key: tuple[str, str]) -> None:
        entry = self._entries[key]
        if entry.pins or not entry.future.done():
            raise AssertionError("attempt to evict a pinned or pending block")
        if entry.handle is not None:
            assert self._device is not None
            self._device.free(entry.handle)
        for tier in ("gpu", "ram"):
            ledger_key = self._ledger_key(entry.block, tier)
            if any(a.key == ledger_key for a in self.ledger.snapshot()):
                allocation = next(a for a in self.ledger.snapshot() if a.key == ledger_key)
                (self.ledger.cancel if allocation.state == "reserved" else self.ledger.evict)(ledger_key)
        del self._entries[key]

    def _make_room(self, tier: str, size: int) -> bool:
        # A GPU-only entry must be removed completely on device eviction.
        if size > self.ledger.capacity[tier]:
            return False

        def enough() -> bool:
            if self.ledger.available(tier) < size:
                return False
            probe = getattr(self._device, "memory_info", None) if tier == "gpu" else None
            if not callable(probe):
                return True
            free, total = probe()
            if (type(free) is not int or type(total) is not int or
                    not 0 <= free <= total):
                raise RuntimeError("invalid device memory telemetry")
            # Driver free memory does not yet include all of our scheduled
            # reservations. Count pending GPU bytes before admitting another
            # block; an in-flight allocation may be counted twice, safely.
            pending = sum(item.size for item in self.ledger.snapshot()
                          if item.tier == "gpu" and item.state == "reserved")
            return free >= size + pending + self._gpu_headroom_bytes

        for key, entry in tuple(self._entries.items()):
            if enough():
                break
            if entry.pins or not entry.future.done():
                continue
            if tier == "gpu" and entry.handle is not None:
                if entry.data is None:
                    self._remove(key)
                else:
                    assert self._device is not None
                    self._device.free(entry.handle)
                    entry.handle = None
                    self.ledger.evict(self._ledger_key(entry.block, "gpu"))
            elif tier == "ram" and entry.data is not None:
                self._remove(key)
        return enough()

    def stage(self, block: ModelBlock, prefer_gpu: bool = True) -> Future[tuple[str, str]]:
        """Schedule an intact host copy, optionally uploading it to the device.

        If the device is unavailable or full, keep the block in RAM. A caller
        can later call promote to request device residency again. An existing
        GPU-only block retains its handle but has no host bytes; use a lease
        to inspect the actual tiers before consuming it.
        """
        self._validate(block)
        key = self._key(block)
        with self._admission, self._lock:
            if self._closed:
                raise RuntimeError("pool is closed")
            if key in self._entries:
                entry = self._entries[key]
                if entry.block != block:
                    raise ValueError("block identity changed")
                self._entries.move_to_end(key)
                return entry.future
            if not self._make_room("ram", block.size):
                raise BufferError("RAM budget exhausted")
            ram_key = self._ledger_key(block, "ram")
            assert self.ledger.reserve(ram_key, "ram", block.size)
            try:
                gpu = bool(prefer_gpu and self._device and
                           self._make_room("gpu", block.size) and
                           self.ledger.reserve(self._ledger_key(block, "gpu"), "gpu", block.size))
            except BaseException:
                self.ledger.cancel(ram_key)
                raise
            try:
                ready = Event()
                future = self._workers.submit(self._load, block, gpu, ready)
            except BaseException:
                self.ledger.cancel(ram_key)
                if gpu:
                    self.ledger.cancel(self._ledger_key(block, "gpu"))
                raise
            self._entries[key] = _Entry(block, future, gpu)
            ready.set()
            return future

    @contextmanager
    def stage_many_pinned(self, blocks: tuple[ModelBlock, ...],
                          preferred_gpu: frozenset[tuple[str, str]] = frozenset(),
                          *, host_required: bool = True,
                          speculative: bool = False):
        """Keep a batch resident from scheduling through the caller's use.

        Admission and pinning are one critical section. An unrelated request
        cannot evict a ready block between an I/O completion and a lease.
        The GPU tier remains best effort when another request holds a lease.
        """
        keys = [self._key(block) for block in blocks]
        if type(speculative) is not bool or (speculative and preferred_gpu):
            raise ValueError("speculative staging requires host-only blocks")
        if len(set(keys)) != len(keys) or not preferred_gpu.issubset(keys):
            raise ValueError("duplicate or unknown batch block")
        for block in blocks:
            self._validate(block)
        pinned: list[tuple[str, str]] = []
        with self._admission, self._lock:
            if self._closed:
                raise RuntimeError("pool is closed")
            new_bytes = 0
            for block, key in zip(blocks, keys):
                entry = self._entries.get(key)
                if entry is not None and entry.block != block:
                    raise ValueError("block identity changed")
                if (entry is not None and entry.future.done() and entry.data is None
                        and (host_required or key not in preferred_gpu)):
                    raise BufferError("host copy is not resident")
                if entry is None:
                    new_bytes += block.size
            try:
                # Protect existing requested blocks before considering any
                # evictions needed for the new host allocations.
                for key in keys:
                    entry = self._entries.get(key)
                    if entry is not None:
                        entry.pins += 1
                        pinned.append(key)
                if speculative:
                    # Preserve active leases and GPU copies. Old idle host
                    # copies may be reclaimed to let a bounded next window
                    # overlap the current one. Never evict requested keys.
                    reclaimable = sum(entry.block.size for key, entry in self._entries.items()
                                      if (key not in keys and entry.pins == 0 and
                                          entry.future.done() and entry.data is not None and
                                          entry.handle is None))
                    if self.ledger.available("ram") + reclaimable < new_bytes:
                        raise BufferError("RAM headroom unavailable for speculative batch")
                    for key, entry in tuple(self._entries.items()):
                        if self.ledger.available("ram") >= new_bytes:
                            break
                        if (key not in keys and entry.pins == 0 and
                                entry.future.done() and entry.data is not None and
                                entry.handle is None):
                            self._remove(key)
                    if self.ledger.available("ram") < new_bytes:
                        raise BufferError("RAM headroom unavailable for speculative batch")
                elif not self._make_room("ram", new_bytes):
                    raise BufferError("RAM budget exhausted for pinned batch")
                # Release idle GPU copies that this task does not prefer.
                # An entry with another lease still owns its device handle.
                for key in keys:
                    entry = self._entries.get(key)
                    if (not speculative and entry is not None and
                            key not in preferred_gpu and
                            entry.pins == 1 and entry.handle is not None):
                        assert self._device is not None
                        self._device.free(entry.handle)
                        entry.handle = None
                        self.ledger.evict(self._ledger_key(entry.block, "gpu"))
                futures = []
                for block, key in zip(blocks, keys):
                    futures.append(self.stage(block, prefer_gpu=key in preferred_gpu))
                    if key not in pinned:
                        self._entries[key].pins += 1
                        pinned.append(key)
                self.ledger.check()
            except BaseException:
                for key in pinned:
                    entry = self._entries.get(key)
                    if entry is not None:
                        entry.pins -= 1
                raise
        try:
            yield tuple(futures)
        finally:
            with self._lock:
                for key in pinned:
                    entry = self._entries.get(key)
                    if entry is not None:
                        entry.pins -= 1
                self.ledger.check()
            self._signal_capacity_change()

    def _load(self, block: ModelBlock, gpu: bool, ready: Event) -> tuple[str, str]:
        ready.wait()
        key = self._key(block)
        handle = None
        try:
            # The loader reads an exact range; the digest verifies the bytes
            # actually retained rather than a mutable source path.
            data = self._loader.submit(Block(block.path, block.offset, block.size)).result()
            if not hmac.compare_digest(sha256(data).hexdigest(), block.sha256_hex):
                raise ValueError("model block integrity mismatch")
            handle = self._device.upload(data) if gpu and self._device else None
            if gpu and handle is None:
                raise RuntimeError("device upload returned no handle")
            with self._lock:
                entry = self._entries[key]
                entry.data, entry.handle = data, handle
                self.ledger.complete(self._ledger_key(block, "ram"))
                if gpu:
                    self.ledger.complete(self._ledger_key(block, "gpu"))
                self.ledger.check()
            return key
        except BaseException:
            with self._lock:
                if handle is not None:
                    assert self._device is not None
                    self._device.free(handle)
                # The future is still running; release only its own reservations.
                for tier in ("ram", "gpu"):
                    ledger_key = self._ledger_key(block, tier)
                    allocation = next((a for a in self.ledger.snapshot() if a.key == ledger_key), None)
                    if allocation is not None:
                        (self.ledger.cancel if allocation.state == "reserved" else self.ledger.evict)(ledger_key)
                self._entries.pop(key, None)
            self._signal_capacity_change()
            raise

    @contextmanager
    def stage_device_only(self, block: ModelBlock):
        """Pin one verified device copy and release its host copy."""
        with self.stage_device_only_many((block,)) as residents:
            yield residents[self._key(block)]

    @contextmanager
    def stage_device_only_many(self, blocks: tuple[ModelBlock, ...]):
        """Verify/upload a bounded parallel group, then release host copies.

        The combined temporary host allocations must fit RAM. Already leased
        host copies cannot be discarded. The device adapter must be safe for
        calls from multiple staging workers. No GPU arithmetic is implied.
        """
        if not blocks:
            raise ValueError("empty device-only group")
        if self._device is None:
            raise RuntimeError("device adapter required")
        keys = tuple(self._key(block) for block in blocks)
        with self.stage_many_pinned(blocks, frozenset(keys),
                                    host_required=False) as futures:
            failure = None
            for future in futures:
                try:
                    future.result()
                except BaseException as error:
                    if failure is None:
                        failure = error
            if failure is not None:
                raise failure
            for key in keys:
                if not self.promote(*key):
                    raise BufferError("GPU budget exhausted for device-only block")
            with self._lock:
                if any(self._entries[key].data is not None and
                       self._entries[key].pins != 1 for key in keys):
                    raise BufferError("host copy has another active lease")
                for block, key in zip(blocks, keys):
                    entry = self._entries[key]
                    if entry.data is not None:
                        entry.data = None
                        self.ledger.evict(self._ledger_key(block, "ram"))
                self.ledger.check()
            with ExitStack() as leases:
                yield {key: leases.enter_context(self.lease(*key)) for key in keys}

    @contextmanager
    def stage_streamed_device_only(self, block: ModelBlock, chunk_bytes: int):
        """Pin one streamed block using the shared bounded group protocol."""
        with self.stage_streamed_device_only_many((block,), chunk_bytes) as residents:
            yield residents[self._key(block)]

    def _stream_to_device(self, block: ModelBlock, chunk_bytes: int) -> object:
        """Return a verified handle; a failed transfer frees its own handle."""
        assert self._device is not None
        handle = None
        try:
            handle = self._device.allocate(block.size)
            if handle is None:
                raise RuntimeError("device allocation returned no handle")
            digest = sha256()
            with open(block.path, "rb") as stream:
                stream.seek(block.offset)
                remaining = block.size
                position = 0
                while remaining:
                    take = min(remaining, chunk_bytes)
                    chunk = stream.read(take)
                    if len(chunk) != take:
                        raise EOFError("short read during streamed upload")
                    digest.update(chunk)
                    self._device.write_chunk(handle, position, chunk)
                    position += take
                    remaining -= take
            if not hmac.compare_digest(digest.hexdigest(), block.sha256_hex):
                raise ValueError("model block integrity mismatch")
            return handle
        except BaseException:
            if handle is not None:
                self._device.free(handle)
            raise

    @contextmanager
    def stage_streamed_device_only_many(self, blocks: tuple[ModelBlock, ...],
                                        chunk_bytes: int):
        """Read and verify several oversized blocks concurrently under one RAM cap.

        Each worker owns a reserved chunk buffer. No handle is exposed until
        every block verifies. The adapter's chunk writes must be synchronous
        and safe to call from different workers (it may serialize internally).
        """
        if not blocks or len(blocks) > self.workers:
            raise ValueError("invalid streamed group size")
        keys = tuple(self._key(block) for block in blocks)
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate streamed block")
        for block in blocks:
            self._validate(block)
        if (type(chunk_bytes) is not int or chunk_bytes <= 0 or
                chunk_bytes > self.ledger.capacity["ram"]):
            raise ValueError("invalid streaming RAM chunk limit")
        if (self._device is None or
                not callable(getattr(self._device, "allocate", None)) or
                not callable(getattr(self._device, "write_chunk", None))):
            raise RuntimeError("device adapter lacks synchronous chunk upload")
        pinned: list[tuple[str, str]] = []
        new: list[tuple[ModelBlock, tuple[str, str], int]] = []
        transfers = []
        handles: dict[tuple[str, str], object] = {}
        with self.admission():
            try:
                with self._lock:
                    if self._closed:
                        raise RuntimeError("pool is closed")
                    # Check all identities before mutating reservations.
                    for block, key in zip(blocks, keys):
                        entry = self._entries.get(key)
                        if entry is not None and entry.block != block:
                            raise ValueError("block identity changed")
                        if entry is not None and (not entry.future.done() or
                                entry.data is not None or entry.handle is None):
                            raise BufferError("block is not device-only and ready")
                    for key in keys:
                        entry = self._entries.get(key)
                        if entry is not None:
                            entry.pins += 1
                            pinned.append(key)
                    missing = [(block, key) for block, key in zip(blocks, keys)
                               if key not in self._entries]
                    for block, key in missing:
                        if not self._make_room("gpu", block.size):
                            raise BufferError("GPU budget exhausted for streamed block")
                        gpu_key = self._ledger_key(block, "gpu")
                        assert self.ledger.reserve(gpu_key, "gpu", block.size)
                        future: Future[tuple[str, str]] = Future()
                        self._entries[key] = _Entry(block, future, True, pins=1)
                        pinned.append(key)
                        new.append((block, key, 0))
                    # Reuse consumes no transfer RAM. Divide the free RAM
                    # after protecting active leases and evicting idle copies.
                    if new and not self._make_room("ram", len(new)):
                        raise BufferError("RAM chunk budget exhausted")
                    per_worker = (min(chunk_bytes, self.ledger.available("ram") //
                                      len(new)) if new else 0)
                    new = [(block, key, per_worker) for block, key, _ in new]
                    for block, _, size in new:
                        if not self._make_room("ram", size):
                            raise BufferError("RAM chunk budget exhausted")
                        assert self.ledger.reserve(
                            self._ledger_key(block, "ram") + ":stream", "ram", size)
                    self.ledger.check()
                for block, key, size in new:
                    transfers.append((key, self._workers.submit(
                        self._stream_to_device, block, size)))
                failure = None
                for key, future in transfers:
                    try:
                        handles[key] = future.result()
                    except BaseException as error:
                        if failure is None:
                            failure = error
                if failure is not None:
                    raise failure
                with self._lock:
                    for block, key, _ in new:
                        entry = self._entries[key]
                        entry.handle = handles[key]
                        self.ledger.complete(self._ledger_key(block, "gpu"))
                        self.ledger.cancel(self._ledger_key(block, "ram") + ":stream")
                        entry.future.set_result(key)
                    self.ledger.check()
            except BaseException:
                # Submission can fail after earlier workers started. Drain
                # them before releasing their reservations or device handles.
                for key, future in transfers:
                    if key not in handles:
                        try:
                            handles[key] = future.result()
                        except BaseException:
                            pass
                for handle in handles.values():
                    self._device.free(handle)
                with self._lock:
                    for block, key, _ in new:
                        for tier_key in (self._ledger_key(block, "ram") + ":stream",
                                         self._ledger_key(block, "gpu")):
                            allocation = next((a for a in self.ledger.snapshot()
                                               if a.key == tier_key), None)
                            if allocation is not None:
                                (self.ledger.cancel if allocation.state == "reserved"
                                 else self.ledger.evict)(tier_key)
                        entry = self._entries.pop(key)
                        entry.future.cancel()
                    for key in pinned:
                        if key not in {item[1] for item in new}:
                            self._entries[key].pins -= 1
                    self.ledger.check()
                raise
        try:
            with ExitStack() as leases:
                yield {key: leases.enter_context(self.lease(*key)) for key in keys}
        finally:
            with self._lock:
                for key in pinned:
                    self._entries[key].pins -= 1
            self._signal_capacity_change()

    @contextmanager
    def lease(self, model: str, name: str):
        """Keep a fully loaded block alive while its bytes or handle are used."""
        key = (model, name)
        with self._lock:
            entry = self._entries[key]
            if not entry.future.done() or entry.future.exception() is not None:
                raise RuntimeError("block is not ready")
            entry.pins += 1
            self._entries.move_to_end(key)
            result = Resident(entry.data, entry.handle)
        try:
            yield result
        finally:
            with self._lock:
                entry.pins -= 1
            self._signal_capacity_change()

    def promote(self, model: str, name: str) -> bool:
        """Copy a ready host block to the device when capacity is available."""
        with self._admission, self._lock:
            entry = self._entries[(model, name)]
            if not entry.future.done() or entry.future.exception() is not None:
                raise RuntimeError("block is not ready")
            if entry.handle is not None:
                return True
            if entry.data is None:
                raise RuntimeError("block has no retained host or device copy")
            if self._device is None or not self._make_room("gpu", entry.block.size):
                return False
            key = self._ledger_key(entry.block, "gpu")
            assert self.ledger.reserve(key, "gpu", entry.block.size)
            try:
                handle = self._device.upload(entry.data)
                if handle is None:
                    raise RuntimeError("device upload returned no handle")
            except BaseException:
                self.ledger.cancel(key)
                raise
            entry.handle = handle
            self.ledger.complete(key)
            self.ledger.check()
            return True

    def close(self) -> None:
        with self._admission, self._lock:
            if any(e.pins for e in self._entries.values()):
                raise RuntimeError("cannot close while a model is leased")
            self._closed = True
        self._signal_capacity_change()
        self._workers.shutdown(wait=True)
        self._loader.close()
        with self._lock:
            for key in tuple(self._entries):
                self._remove(key)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
