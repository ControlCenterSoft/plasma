"""Transactional accounting for GPU and host-memory residency.

Planning only: no physical allocations or device transfers are performed.
"""
from dataclasses import dataclass
from typing import Literal

Tier = Literal["gpu", "ram"]


@dataclass(frozen=True)
class Allocation:
    key: str
    tier: Tier
    size: int
    state: Literal["reserved", "resident"]


class ResidencyLedger:
    def __init__(self, gpu_bytes: int, ram_bytes: int,
                 gpu_reserved: int = 0, ram_reserved: int = 0):
        if min(gpu_bytes, ram_bytes, gpu_reserved, ram_reserved) < 0:
            raise ValueError("negative budget")
        if gpu_reserved > gpu_bytes or ram_reserved > ram_bytes:
            raise ValueError("reservation exceeds capacity")
        self.capacity = {"gpu": gpu_bytes - gpu_reserved,
                         "ram": ram_bytes - ram_reserved}
        self._entries: dict[str, Allocation] = {}

    def _tier(self, tier: str) -> None:
        if tier not in self.capacity:
            raise ValueError("unknown memory tier")

    def used(self, tier: Tier) -> int:
        self._tier(tier)
        return sum(a.size for a in self._entries.values() if a.tier == tier)

    def available(self, tier: Tier) -> int:
        return self.capacity[tier] - self.used(tier)

    def snapshot(self) -> tuple[Allocation, ...]:
        return tuple(self._entries[k] for k in sorted(self._entries))

    def reserve(self, key: str, tier: Tier, size: int) -> bool:
        self._tier(tier)
        if not key or size <= 0:
            raise ValueError("invalid allocation")
        if key in self._entries:
            raise ValueError("duplicate allocation")
        if size > self.available(tier):
            return False
        self._entries[key] = Allocation(key, tier, size, "reserved")
        return True

    def complete(self, key: str) -> None:
        item = self._entries[key]
        if item.state != "reserved":
            raise ValueError("allocation already resident")
        self._entries[key] = Allocation(key, item.tier, item.size, "resident")

    def cancel(self, key: str) -> None:
        item = self._entries[key]
        if item.state != "reserved":
            raise ValueError("only pending reservations can be cancelled")
        del self._entries[key]

    def evict(self, key: str) -> None:
        item = self._entries[key]
        if item.state != "resident":
            raise ValueError("cannot evict an in-flight allocation")
        del self._entries[key]

    def move(self, key: str, target: Tier) -> bool:
        """Relocate a resident allocation atomically."""
        self._tier(target)
        item = self._entries[key]
        if item.state != "resident":
            raise ValueError("cannot relocate an in-flight allocation")
        if item.tier == target:
            return True
        if item.size > self.available(target):
            return False
        self._entries[key] = Allocation(key, target, item.size, "resident")
        return True

    def check(self) -> None:
        for tier in self.capacity:
            if not 0 <= self.used(tier) <= self.capacity[tier]:
                raise AssertionError("memory capacity invariant violated")
