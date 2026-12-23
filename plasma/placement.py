"""Plasma: original capacity-aware weight placement planning.

Planning only: no tensors, storage I/O or device transfers occur here.
"""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Weight:
    key: str
    bytes: int
    demand: float
    mandatory: bool = False


@dataclass(frozen=True)
class Limits:
    gpu_bytes: int
    ram_bytes: int
    gpu_reserved_bytes: int = 0
    ram_reserved_bytes: int = 0


@dataclass(frozen=True)
class Placement:
    gpu: tuple[str, ...]
    ram: tuple[str, ...]
    nvme: tuple[str, ...]
    gpu_used: int
    ram_used: int
    total_weight_bytes: int


def plan(weights: list[Weight], limits: Limits) -> Placement:
    """Place mandatory weights first, then higher-demand bytes efficiently.

    GPU residency is preferred; remaining weights use RAM or NVMe.
    Weights are atomic. This is a deterministic greedy baseline, not an
    optimal solver or an executor. Mandatory weights must fit GPU memory.
    """
    if any(v < 0 for v in (limits.gpu_bytes, limits.ram_bytes,
                           limits.gpu_reserved_bytes, limits.ram_reserved_bytes)):
        raise ValueError('negative memory limit')
    if limits.gpu_reserved_bytes > limits.gpu_bytes or limits.ram_reserved_bytes > limits.ram_bytes:
        raise ValueError('reserved memory exceeds capacity')
    seen = set()
    for w in weights:
        if not w.key or w.key in seen or w.bytes <= 0 or not isfinite(w.demand) or w.demand < 0:
            raise ValueError('invalid weight metadata')
        seen.add(w.key)
    gpu_free = limits.gpu_bytes - limits.gpu_reserved_bytes
    ram_free = limits.ram_bytes - limits.ram_reserved_bytes
    gpu, ram, nvme = [], [], []
    mandatory = sorted((w for w in weights if w.mandatory), key=lambda w: w.key)
    optional = sorted((w for w in weights if not w.mandatory),
                      key=lambda w: (-w.demand / w.bytes, -w.demand, w.key))
    for w in mandatory:
        if w.bytes > gpu_free:
            raise ValueError('mandatory GPU weights do not fit')
        gpu.append(w.key)
        gpu_free -= w.bytes
    for w in optional:
        if w.bytes <= gpu_free:
            gpu.append(w.key)
            gpu_free -= w.bytes
        elif w.bytes <= ram_free:
            ram.append(w.key)
            ram_free -= w.bytes
        else:
            nvme.append(w.key)
    return Placement(tuple(gpu), tuple(ram), tuple(nvme),
                     limits.gpu_bytes - limits.gpu_reserved_bytes - gpu_free,
                     limits.ram_bytes - limits.ram_reserved_bytes - ram_free,
                     sum(w.bytes for w in weights))
