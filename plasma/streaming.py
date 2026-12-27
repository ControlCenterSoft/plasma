"""Bounded windows for reading several model files under one memory budget.

Each window contains work from every model and holds its leases until the
consumer advances. This is weight staging, not language-model execution.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

from .multimodel import ModelPool
from .task_placement import (Demand, Task, TaskSession, plan_tiered_tasks,
                             use_tiered_tasks)


MAX_WINDOWS = 4096


@dataclass(frozen=True)
class ModelSequence:
    model: str
    windows: tuple[tuple[Demand, ...], ...]


@dataclass(frozen=True)
class WindowSession:
    index: int
    session: TaskSession


@contextmanager
def stream_model_windows(pool: ModelPool, sequences: tuple[ModelSequence, ...],
                         *, chunk_bytes: int | None = None,
                         wait_timeout: float = 0.0) -> Iterator[Iterator[WindowSession]]:
    """Keep every model present while moving through bounded weight windows.

    Plan every window first, without file I/O, so a statically impossible
    later window cannot expose earlier ones. Previous leases are released
    before the next window is admitted. On early exit or error, closing the
    iterator releases the current window as well. This does not prefetch a
    future window while the current one is in use.
    """
    if len(sequences) < 2 or len({item.model for item in sequences}) != len(sequences):
        raise ValueError("at least two distinct models are required")
    count = len(sequences[0].windows)
    if not 1 <= count <= MAX_WINDOWS:
        raise ValueError("invalid streaming window count")
    if any(not item.model or len(item.windows) != count or
           any(not demands for demands in item.windows) for item in sequences):
        raise ValueError("all models need the same nonempty window count")
    tasks_by_window = tuple(tuple(Task(f"window:{index}:{position}", item.model,
                                       item.windows[index])
                                  for position, item in enumerate(sequences))
                            for index in range(count))
    for tasks in tasks_by_window:
        plan = plan_tiered_tasks(list(tasks), pool.ledger.capacity["ram"],
                                 pool.ledger.capacity["gpu"], chunk_bytes)
        if plan.gpu_only and pool._device is None:
            raise RuntimeError("device adapter required for streaming windows")

    def iterate() -> Iterator[WindowSession]:
        for index, tasks in enumerate(tasks_by_window):
            with use_tiered_tasks(pool, list(tasks), chunk_bytes=chunk_bytes,
                                  wait_timeout=wait_timeout) as session:
                yield WindowSession(index, session)

    windows = iterate()
    try:
        yield windows
    finally:
        windows.close()
