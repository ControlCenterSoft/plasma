"""Thread-safe pinned expert residency with deterministic LRU eviction.

This is a CPU host-memory accounting primitive, not a physical allocator.
"""
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock
from typing import Callable, Iterator, Generic, TypeVar

T = TypeVar("T")

@dataclass
class _Entry(Generic[T]):
    value: T
    size: int
    pins: int = 0


class PinnedCache(Generic[T]):
    """Single-flight loading under a lock, and no eviction of active entries.

    The factory is called under the lock to prevent duplicate concurrent
    loads. Keep factories short and avoid calling back into this cache.
    """
    def __init__(self, capacity_bytes: int):
        if capacity_bytes < 0:
            raise ValueError("negative capacity")
        self.capacity_bytes = capacity_bytes
        self._lock = RLock()
        self._items: OrderedDict[str, _Entry[T]] = OrderedDict()
        self._used = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._used

    def snapshot(self) -> tuple[tuple[str, int, int], ...]:
        with self._lock:
            return tuple((key, entry.size, entry.pins)
                         for key, entry in self._items.items())

    @contextmanager
    def acquire(self, key: str, size: int, factory: Callable[[], T]) -> Iterator[T]:
        """Pin a cached value for the duration of a context.

        If no unpinned space can be freed, raise MemoryError rather than
        exceeding the configured retained-payload budget.
        """
        if not key or size <= 0 or size > self.capacity_bytes:
            raise ValueError("invalid key or allocation size")
        with self._lock:
            entry = self._items.get(key)
            if entry is not None:
                if entry.size != size:
                    raise ValueError("cache identity reused with different size")
                self.hits += 1
                self._items.move_to_end(key)
            else:
                self.misses += 1
                reclaimable = sum(item.size for item in self._items.values()
                                  if item.pins == 0)
                if self._used + size - reclaimable > self.capacity_bytes:
                    raise MemoryError("all available cache space is pinned")
                # Load first: a failed factory must not evict healthy entries.
                # This may temporarily increase process RSS above the cache budget.
                value = factory()
                while self._used + size > self.capacity_bytes:
                    victim = next(name for name, item in self._items.items()
                                  if item.pins == 0)
                    removed = self._items.pop(victim)
                    self._used -= removed.size
                    self.evictions += 1
                entry = _Entry(value, size)
                self._items[key] = entry
                self._used += size
            entry.pins += 1
        try:
            yield entry.value
        finally:
            with self._lock:
                entry.pins -= 1
                if entry.pins < 0:
                    raise AssertionError("negative pin count")
