"""Concurrent, bounded staging of independently verified model weight blocks.

This module moves real file bytes into RAM. A caller-supplied device adapter
may copy them to device memory. It does not execute a language model.
"""

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import hmac
from threading import Event, RLock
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
    data: bytes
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
                 workers: int = 2):
        if workers < 1:
            raise ValueError("workers must be positive")
        self.ledger = ResidencyLedger(gpu_bytes, ram_bytes)
        self._device = device
        self._loader = StorageLoader(workers, ram_bytes if ram_bytes > 0 else 1)
        self._workers = ThreadPoolExecutor(max_workers=workers)
        self._entries: OrderedDict[tuple[str, str], _Entry] = OrderedDict()
        self._lock = RLock()
        self._closed = False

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
        # A GPU eviction retains the host copy, so it remains immediately usable.
        if size > self.ledger.capacity[tier]:
            return False
        for key, entry in tuple(self._entries.items()):
            if self.ledger.available(tier) >= size:
                break
            if entry.pins or not entry.future.done():
                continue
            if tier == "gpu" and entry.handle is not None:
                assert self._device is not None
                self._device.free(entry.handle)
                entry.handle = None
                self.ledger.evict(self._ledger_key(entry.block, "gpu"))
            elif tier == "ram":
                self._remove(key)
        return size <= self.ledger.available(tier)

    def stage(self, block: ModelBlock, prefer_gpu: bool = True) -> Future[tuple[str, str]]:
        """Schedule an intact host copy, optionally uploading it to the device.

        If the device is unavailable or full, keep the block in RAM. A caller
        can later call promote to request device residency again.
        """
        self._validate(block)
        key = self._key(block)
        with self._lock:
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
            gpu = bool(prefer_gpu and self._device and
                       self._make_room("gpu", block.size) and
                       self.ledger.reserve(self._ledger_key(block, "gpu"), "gpu", block.size))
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
                          preferred_gpu: frozenset[tuple[str, str]] = frozenset()):
        """Keep a batch resident from scheduling through the caller's use.

        Admission and pinning are one critical section. An unrelated request
        cannot evict a ready block between an I/O completion and a lease.
        The GPU tier remains best effort when another request holds a lease.
        """
        keys = [self._key(block) for block in blocks]
        if len(set(keys)) != len(keys) or not preferred_gpu.issubset(keys):
            raise ValueError("duplicate or unknown batch block")
        for block in blocks:
            self._validate(block)
        pinned: list[tuple[str, str]] = []
        with self._lock:
            if self._closed:
                raise RuntimeError("pool is closed")
            new_bytes = 0
            for block, key in zip(blocks, keys):
                entry = self._entries.get(key)
                if entry is not None and entry.block != block:
                    raise ValueError("block identity changed")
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
                if not self._make_room("ram", new_bytes):
                    raise BufferError("RAM budget exhausted for pinned batch")
                # Release idle GPU copies that this task does not prefer.
                # An entry with another lease still owns its device handle.
                for key in keys:
                    entry = self._entries.get(key)
                    if (entry is not None and key not in preferred_gpu and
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

    def _load(self, block: ModelBlock, gpu: bool, ready: Event) -> tuple[str, str]:
        ready.wait()
        key = self._key(block)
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
                # The future is still running; release only its own reservations.
                for tier in ("ram", "gpu"):
                    ledger_key = self._ledger_key(block, tier)
                    allocation = next((a for a in self.ledger.snapshot() if a.key == ledger_key), None)
                    if allocation is not None:
                        (self.ledger.cancel if allocation.state == "reserved" else self.ledger.evict)(ledger_key)
                self._entries.pop(key, None)
            raise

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

    def promote(self, model: str, name: str) -> bool:
        """Copy a ready host block to the device when capacity is available."""
        with self._lock:
            entry = self._entries[(model, name)]
            if not entry.future.done() or entry.future.exception() is not None:
                raise RuntimeError("block is not ready")
            if entry.handle is not None:
                return True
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
        with self._lock:
            if any(e.pins for e in self._entries.values()):
                raise RuntimeError("cannot close while a model is leased")
            self._closed = True
        self._workers.shutdown(wait=True)
        self._loader.close()
        with self._lock:
            for key in tuple(self._entries):
                self._remove(key)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
