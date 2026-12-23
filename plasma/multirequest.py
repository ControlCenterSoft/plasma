"""Deterministic multi-request expert scheduling experiment."""
from collections import OrderedDict
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Work:
    expert: int
    size: int
    compute_ms: float


@dataclass(frozen=True)
class Request:
    identifier: str
    arrival_ms: float
    tasks: tuple[Work, ...]


@dataclass(frozen=True)
class RequestResult:
    identifier: str
    arrival_ms: float
    completion_ms: float
    latency_ms: float


@dataclass(frozen=True)
class RunResult:
    elapsed_ms: float
    hits: int
    misses: int
    transferred_bytes: int
    requests: tuple[RequestResult, ...]


def run(requests: list[Request], capacity_bytes: int,
        bandwidth_bytes_ms: float, policy: str = 'round_robin') -> RunResult:
    """Online round-robin or cache-affinity scheduling with bounded skips."""
    if capacity_bytes < 0 or not isfinite(bandwidth_bytes_ms) or bandwidth_bytes_ms <= 0:
        raise ValueError('invalid resource parameters')
    if policy not in ('round_robin', 'affinity'):
        raise ValueError('unknown policy')
    ids = [r.identifier for r in requests]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate request identifier')
    sizes = {}
    for r in requests:
        if not r.identifier or not isfinite(r.arrival_ms) or r.arrival_ms < 0:
            raise ValueError('invalid request')
        for t in r.tasks:
            if t.expert < 0 or t.size <= 0 or not isfinite(t.compute_ms) or t.compute_ms < 0:
                raise ValueError('invalid work')
            if t.expert in sizes and sizes[t.expert] != t.size:
                raise ValueError('conflicting expert size')
            sizes[t.expert] = t.size
    clock = 0.0
    cache = OrderedDict()
    occupied = 0
    positions = [0] * len(requests)
    completed = {}
    skipped = [0] * len(requests)
    last = -1
    hits = misses = transferred = 0
    while len(completed) < len(requests):
        ready = [i for i, r in enumerate(requests)
                 if i not in completed and r.arrival_ms <= clock]
        if not ready:
            clock = min(r.arrival_ms for i, r in enumerate(requests) if i not in completed)
            ready = [i for i, r in enumerate(requests)
                     if i not in completed and r.arrival_ms <= clock]
        for i in ready:
            if positions[i] == len(requests[i].tasks):
                completed[i] = clock
        ready = [i for i in ready if i not in completed]
        if not ready:
            continue
        ordered = sorted(ready, key=lambda i: ((i-last-1) % len(requests), i))
        forced = [i for i in ordered if skipped[i] >= 3]
        if policy == 'affinity' and not forced:
            cached = [i for i in ordered if requests[i].tasks[positions[i]].expert in cache]
            chosen = cached[0] if cached else ordered[0]
        else:
            chosen = forced[0] if forced else ordered[0]
        for i in ready:
            skipped[i] = 0 if i == chosen else skipped[i] + 1
        last = chosen
        t = requests[chosen].tasks[positions[chosen]]
        if t.expert in cache:
            hits += 1
            cache.move_to_end(t.expert)
        else:
            misses += 1
            transferred += t.size
            clock += t.size / bandwidth_bytes_ms
            if t.size <= capacity_bytes:
                while occupied + t.size > capacity_bytes:
                    _, evicted = cache.popitem(last=False)
                    occupied -= evicted
                cache[t.expert] = t.size
                occupied += t.size
        clock += t.compute_ms
        positions[chosen] += 1
        if positions[chosen] == len(requests[chosen].tasks):
            completed[chosen] = clock
    result = tuple(RequestResult(r.identifier, r.arrival_ms, completed[i],
                                 completed[i]-r.arrival_ms)
                   for i, r in enumerate(requests))
    return RunResult(clock, hits, misses, transferred, result)
