"""Plasma: deterministic model-transition scheduling research.

Models are loaded into host RAM before transfer to device memory. Preparation
may overlap execution, but device activation is exclusive. No real weights
are read and no GPU kernels are launched.
"""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Stage:
    model: str
    execution_ms: float
    weight_bytes: int


@dataclass(frozen=True)
class Transition:
    model: str
    start_ms: float
    finish_ms: float
    host_prepared_at_ms: float
    device_ready_at_ms: float
    stall_ms: float


@dataclass(frozen=True)
class Report:
    total_ms: float
    transitions: tuple[Transition, ...]
    host_bytes_peak: int
    device_bytes_peak: int


def simulate(stages: list[Stage], host_capacity: int, device_capacity: int,
             disk_bytes_ms: float, device_bytes_ms: float,
             ahead: bool = True) -> Report:
    """Compare cold switching against one-stage-ahead host preparation.

    Disk and host-to-device transfers each use one serialized lane. Device
    execution is exclusive. Host preparation may overlap current execution.
    Device memory holds one active model, and a model can be reused without
    reload when consecutive stages name the same model.
    """
    if host_capacity < 0 or device_capacity < 0:
        raise ValueError("negative capacity")
    if any(not isfinite(x) or x <= 0 for x in (disk_bytes_ms, device_bytes_ms)):
        raise ValueError("invalid bandwidth")
    sizes = {}
    for s in stages:
        if not s.model or s.weight_bytes <= 0 or not isfinite(s.execution_ms) or s.execution_ms < 0:
            raise ValueError("invalid stage")
        if s.model in sizes and sizes[s.model] != s.weight_bytes:
            raise ValueError("inconsistent model size")
        sizes[s.model] = s.weight_bytes
        if s.weight_bytes > host_capacity or s.weight_bytes > device_capacity:
            raise ValueError("model exceeds available capacity")
    now = disk_free = device_free = 0.0
    active = None
    prepared = {}
    rows = []
    for index, stage in enumerate(stages):
        start = now
        if stage.model != active:
            if stage.model in prepared:
                host_ready = prepared.pop(stage.model)
            else:
                disk_free = max(disk_free, now) + stage.weight_bytes / disk_bytes_ms
                host_ready = disk_free
            device_free = max(device_free, host_ready, now) + stage.weight_bytes / device_bytes_ms
            now = device_free
            active = stage.model
        else:
            host_ready = now
        stall = now - start
        begin_execution = now
        now += stage.execution_ms
        if ahead and index + 1 < len(stages):
            nxt = stages[index + 1]
            if nxt.model != active and nxt.model not in prepared:
                # The current active model is assumed to occupy host memory
                # while the next model is being prepared.
                if stage.weight_bytes + nxt.weight_bytes <= host_capacity:
                    disk_free = max(disk_free, begin_execution) + nxt.weight_bytes / disk_bytes_ms
                    prepared[nxt.model] = disk_free
        rows.append(Transition(stage.model, start, now, host_ready, begin_execution, stall))
    return Report(now, tuple(rows), max((s.weight_bytes for s in stages), default=0),
                  max((s.weight_bytes for s in stages), default=0))
