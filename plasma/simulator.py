"""Deterministic discrete-event simulator for expert-weight residency.

This is a research simulator, not an inference engine. All time units are
milliseconds. The simulator models a single serialized transfer channel and
one serialized compute channel; their work can overlap.
"""
from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Event:
    expert: int
    compute_ms: float = 1.0


@dataclass(frozen=True)
class Result:
    elapsed_ms: float
    hits: int
    misses: int
    transfer_ms: float
    compute_ms: float


def generate_trace(layers: int = 12, steps: int = 32,
                   experts_per_layer: int = 16, active: int = 2,
                   seed: int = 7) -> list[Event]:
    """Repeatable synthetic workload with layer-local expert IDs."""
    import random
    if min(layers, steps, experts_per_layer, active) <= 0:
        raise ValueError("all dimensions must be positive")
    if active > experts_per_layer:
        raise ValueError("active exceeds experts_per_layer")
    rng = random.Random(seed)
    trace = []
    for _ in range(steps):
        for layer in range(layers):
            for e in rng.sample(range(experts_per_layer), active):
                trace.append(Event(layer * experts_per_layer + e))
    return trace


def simulate(events: Iterable[Event], capacity: int, load_ms: float = 2.0,
             policy: str = "lru") -> Result:
    """Compare LRU and frequency-aware eviction without future information.

    A cache entry occupies one slot. Misses block compute until the serialized
    transfer completes. The compute and transfer timelines are tracked
    separately, allowing subsequent extensions to model prefetch.
    """
    if capacity < 0 or load_ms < 0:
        raise ValueError("invalid capacity or transfer latency")
    if policy not in ("lru", "frequency"):
        raise ValueError("unknown policy")
    cache: OrderedDict[int, None] = OrderedDict()
    counts: dict[int, int] = {}
    ready = compute_clock = transfer_clock = 0.0
    hits = misses = 0
    total_compute = 0.0
    for event in events:
        if event.compute_ms < 0:
            raise ValueError("negative compute duration")
        counts[event.expert] = counts.get(event.expert, 0) + 1
        if event.expert in cache:
            hits += 1
            cache.move_to_end(event.expert)
        else:
            misses += 1
            transfer_clock = max(transfer_clock, compute_clock) + load_ms
            if capacity:
                if len(cache) == capacity:
                    if policy == "lru":
                        cache.popitem(last=False)
                    else:
                        victim = min(cache, key=lambda x: counts.get(x, 0))
                        del cache[victim]
                cache[event.expert] = None
        compute_clock = max(compute_clock, transfer_clock) + event.compute_ms
        total_compute += event.compute_ms
        ready = max(ready, compute_clock)
    return Result(ready, hits, misses, misses * load_ms, total_compute)
