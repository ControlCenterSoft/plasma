"""Bounded windows for reading several model files under one memory budget.

Each window contains work from every model and holds its leases until the
consumer advances. This is weight staging, not language-model execution.
"""

from contextlib import ExitStack, contextmanager, nullcontext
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
    prefetched_blocks: int = 0


@contextmanager
def stream_model_windows(pool: ModelPool, sequences: tuple[ModelSequence, ...],
                         *, chunk_bytes: int | None = None,
                         wait_timeout: float = 0.0,
                         prefetch_next: bool = True) -> Iterator[Iterator[WindowSession]]:
    """Keep every model present while moving through bounded weight windows.

    Plan every window first, without file I/O, so a statically impossible
    later window cannot expose earlier ones. Previous leases are released
    before the next window is admitted. On early exit or error, closing the
    iterator releases the current window as well. When spare RAM can hold
    every block of the next window, start its verified host reads while the
    current window is leased; otherwise continue without lookahead.
    """
    if type(prefetch_next) is not bool:
        raise ValueError("prefetch_next must be boolean")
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
    plans = []
    for tasks in tasks_by_window:
        plan = plan_tiered_tasks(list(tasks), pool.ledger.capacity["ram"],
                                 pool.ledger.capacity["gpu"], chunk_bytes)
        if plan.gpu_only and pool._device is None:
            raise RuntimeError("device adapter required for streaming windows")
        plans.append(plan)

    def iterate() -> Iterator[WindowSession]:
        prefetch_context = None
        prefetch_futures = ()
        try:
            for index, tasks in enumerate(tasks_by_window):
                with ExitStack() as active:
                    prefetched = len(prefetch_futures)
                    failure = None
                    for future in prefetch_futures:
                        try:
                            future.result()
                        except BaseException as error:
                            if failure is None:
                                failure = error
                    if failure is not None:
                        context, prefetch_context = prefetch_context, None
                        prefetch_futures = ()
                        context.__exit__(None, None, None)
                        raise failure
                    # The verified next bytes remain pinned until the next
                    # window is admitted. Hold admission only across that
                    # handoff, not while waiting for speculative file I/O.
                    handoff = (pool.admission() if prefetch_context is not None
                               else nullcontext())
                    with handoff:
                        if prefetch_context is not None:
                            context, prefetch_context = prefetch_context, None
                            prefetch_futures = ()
                            context.__exit__(None, None, None)
                        session = active.enter_context(use_tiered_tasks(
                            pool, list(tasks), chunk_bytes=chunk_bytes,
                            wait_timeout=wait_timeout))
                    if prefetch_next and index + 1 < count:
                        next_plan = plans[index + 1]
                        next_blocks = (*next_plan.gpu_only, *next_plan.ram_only)
                        # Do not evict an active request or rely on idle
                        # eviction for speculative reads. GPU-only cached
                        # entries also fail closed in stage_many_pinned.
                        with pool._lock:
                            free_ram = pool.ledger.available("ram")
                        if sum(block.size for block in next_blocks) <= free_ram:
                            candidate = pool.stage_many_pinned(tuple(next_blocks))
                            try:
                                futures = candidate.__enter__()
                            except BufferError:
                                pass
                            else:
                                prefetch_context, prefetch_futures = candidate, futures
                    yield WindowSession(index, session, prefetched)
        finally:
            if prefetch_context is not None:
                for future in prefetch_futures:
                    try:
                        future.result()
                    except BaseException:
                        pass
                prefetch_context.__exit__(None, None, None)

    windows = iterate()
    try:
        yield windows
    finally:
        windows.close()
