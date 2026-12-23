"""Deterministic, online, byte-budgeted expert placement simulator.

A single compute lane and a single transfer lane are modelled. Transfer of
one expert can overlap computation of another, but transfers are serialized.
Predictions are supplied by the caller at request time, never read from future
trace entries. All expert sizes and capacity values are bytes.
"""
from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Task:
    expert: int
    size: int
    compute_ms: float
    predicted_next: int | None = None


@dataclass(frozen=True)
class Metrics:
    elapsed_ms: float
    compute_ms: float
    transfer_ms: float
    blocked_ms: float
    hits: int
    misses: int
    prefetch_issued: int
    prefetch_used: int
    bytes_transferred: int


def run(tasks: Iterable[Task], capacity_bytes: int, bandwidth_bytes_ms: float,
        fixed_latency_ms: float = 0.0, prefetch: bool = False) -> Metrics:
    """Simulate a single request; prediction is a hint, not an oracle.

    Prefetch may overlap the current task's compute. In-flight data is not
    treated as resident until its transfer finishes. Eviction uses LRU, and
    reserved bytes for in-flight prefetch count toward capacity.
    """
    if capacity_bytes < 0 or bandwidth_bytes_ms <= 0 or fixed_latency_ms < 0:
        raise ValueError('invalid resource configuration')
    sequence = list(tasks)
    if any(t.expert < 0 or t.size <= 0 or t.compute_ms < 0 or
           (t.predicted_next is not None and t.predicted_next < 0) for t in sequence):
        raise ValueError('invalid task')
    sizes = {}
    for t in sequence:
        if t.expert in sizes and sizes[t.expert] != t.size:
            raise ValueError('conflicting expert sizes')
        sizes[t.expert] = t.size
    resident = OrderedDict()
    inflight = {}
    prefetched = set()
    compute_clock = transfer_clock = 0.0
    hits = misses = issued = used = 0
    total_transfer = total_compute = blocked = 0.0
    bytes_transferred = 0

    def occupied():
        return sum(sizes[e] for e in resident) + sum(sizes[e] for e in inflight)

    def complete_until(t):
        for e, ready in list(inflight.items()):
            if ready <= t:
                resident[e] = None
                del inflight[e]

    def reserve(e, at):
        nonlocal transfer_clock, total_transfer, bytes_transferred
        if e not in sizes or sizes[e] > capacity_bytes or e in resident or e in inflight:
            return False
        while occupied() + sizes[e] > capacity_bytes:
            if not resident:
                return False
            resident.popitem(last=False)
        duration = fixed_latency_ms + sizes[e] / bandwidth_bytes_ms
        transfer_clock = max(transfer_clock, at) + duration
        inflight[e] = transfer_clock
        total_transfer += duration
        bytes_transferred += sizes[e]
        return True

    for t in sequence:
        complete_until(compute_clock)
        if t.expert in resident:
            hits += 1
            if t.expert in prefetched:
                used += 1
                prefetched.remove(t.expert)
            resident.move_to_end(t.expert)
        else:
            misses += 1
            if t.expert in inflight:
                if t.expert in prefetched:
                    used += 1
                    prefetched.remove(t.expert)
                ready = inflight[t.expert]
            elif t.size > capacity_bytes:
                duration = fixed_latency_ms + t.size / bandwidth_bytes_ms
                transfer_clock = max(transfer_clock, compute_clock) + duration
                total_transfer += duration
                bytes_transferred += t.size
                ready = transfer_clock
            else:
                if not reserve(t.expert, compute_clock):
                    for e in list(inflight):
                        if e != t.expert:
                            del inflight[e]
                    if not reserve(t.expert, compute_clock):
                        raise RuntimeError('failed to reserve demand transfer')
                ready = inflight[t.expert]
            blocked += max(0.0, ready - compute_clock)
            compute_clock = max(compute_clock, ready)
            complete_until(compute_clock)
            if t.expert in resident:
                resident.move_to_end(t.expert)
        start = compute_clock
        compute_clock += t.compute_ms
        total_compute += t.compute_ms
        if prefetch and t.predicted_next is not None and t.predicted_next != t.expert:
            complete_until(start)
            if reserve(t.predicted_next, start):
                issued += 1
                prefetched.add(t.predicted_next)
    return Metrics(compute_clock, total_compute, total_transfer, blocked,
                   hits, misses, issued, used, bytes_transferred)
