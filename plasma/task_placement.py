"""Task-aware, multi-model prefetch planning and staging.

This module uses independently supplied demand estimates. It neither predicts
future requests nor runs inference kernels. The placement plan is a preference:
active leases in the shared model pool can prevent a requested GPU promotion.
"""

from collections import defaultdict
from concurrent.futures import TimeoutError as FutureTimeoutError
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from math import isfinite
from time import monotonic

from .multimodel import ModelBlock, ModelPool, Resident


Key = tuple[str, str]


@dataclass(frozen=True)
class Demand:
    block: ModelBlock
    heat: float


@dataclass(frozen=True)
class Task:
    identifier: str
    model: str
    blocks: tuple[Demand, ...]


@dataclass(frozen=True)
class TaskPlan:
    ordered_blocks: tuple[ModelBlock, ...]
    preferred_gpu: tuple[Key, ...]
    required_ram_bytes: int
    planned_gpu_bytes: int
    models: tuple[str, ...]


def plan_tasks(tasks: list[Task], ram_bytes: int, gpu_bytes: int) -> TaskPlan:
    """Plan deterministic shared placement with one GPU candidate per model.

    If all models' hottest blocks fit together, give each model one GPU
    position before filling remaining space. When even those cannot fit,
    prefer the highest estimated heat per byte. No model is silently omitted
    from host admission; oversized combined RAM demand is rejected up front.
    """
    if ram_bytes < 0 or gpu_bytes < 0:
        raise ValueError("negative memory budget")
    blocks: dict[Key, ModelBlock] = {}
    heat: dict[Key, float] = defaultdict(float)
    ids: set[str] = set()
    for task in tasks:
        if not task.identifier or task.identifier in ids or not task.model or not task.blocks:
            raise ValueError("invalid or duplicate task")
        ids.add(task.identifier)
        task_keys: set[Key] = set()
        for demand in task.blocks:
            block = demand.block
            ModelPool._validate(block)
            if block.model != task.model or not isfinite(demand.heat) or demand.heat < 0:
                raise ValueError("invalid task demand")
            key = (block.model, block.name)
            if key in task_keys:
                raise ValueError("duplicate block in task")
            task_keys.add(key)
            if key in blocks and blocks[key] != block:
                raise ValueError("conflicting block metadata")
            blocks[key] = block
            heat[key] += demand.heat
            if not isfinite(heat[key]):
                raise ValueError("combined task heat overflow")
    if sum(b.size for b in blocks.values()) > ram_bytes:
        raise BufferError("simultaneous models exceed RAM budget")

    by_model: dict[str, list[Key]] = defaultdict(list)
    for key in blocks:
        by_model[key[0]].append(key)

    def rank(key: Key) -> tuple[float, float, str, str]:
        return (-heat[key] / blocks[key].size, -heat[key], key[0], key[1])

    for keys in by_model.values():
        keys.sort(key=rank)
    models = tuple(sorted(by_model))
    # Interleave host I/O across models so a large model does not queue all
    # its reads ahead of another model's first block.
    order = tuple(blocks[key] for index in range(max((len(v) for v in by_model.values()), default=0))
                  for model in models for key in by_model[model][index:index + 1])

    chosen: set[Key] = set()
    free = gpu_bytes
    heads = [by_model[model][0] for model in models]
    if sum(blocks[key].size for key in heads) <= free:
        chosen.update(heads)
        free -= sum(blocks[key].size for key in heads)
    else:
        for key in sorted(heads, key=rank):
            if blocks[key].size <= free:
                chosen.add(key)
                free -= blocks[key].size
    for key in sorted((key for key in blocks if key not in chosen), key=rank):
        if blocks[key].size <= free:
            chosen.add(key)
            free -= blocks[key].size
    return TaskPlan(order, tuple(sorted(chosen)),
                    sum(b.size for b in blocks.values()), gpu_bytes - free, models)


@dataclass(frozen=True)
class StagingResult:
    preferred_gpu: tuple[Key, ...]
    actual_gpu: tuple[Key, ...]
    ram_only: tuple[Key, ...]


@dataclass(frozen=True)
class TaskSession:
    placement: StagingResult
    blocks: dict[Key, Resident]


@dataclass(frozen=True)
class TieredPlan:
    gpu_only: tuple[ModelBlock, ...]
    ram_only: tuple[ModelBlock, ...]
    steady_ram_bytes: int
    gpu_bytes: int
    transfer_buffer_bytes: int
    models: tuple[str, ...]


def _host_relief(blocks: tuple[ModelBlock, ...], needed: int,
                 free_gpu: int, preferred_gpu: frozenset[Key]) -> set[Key]:
    """Find GPU blocks that release enough RAM without overbooking VRAM.

    The usual largest-first choice is cheap, but can reject a feasible batch
    (7, 5, 5 bytes with seven RAM and ten GPU bytes). On that failure, search
    exact reachable byte totals. Bound the fallback so an adversarial batch
    cannot consume unbounded planner memory; exhaustion is reported separately
    from a proven lack of capacity.
    """
    if needed <= 0:
        return set()
    if needed > free_gpu:
        raise BufferError("tiered placement cannot fit host blocks")
    # A size-only choice can offload a cold model even when a hotter block
    # with the same footprint is the task's preferred GPU resident. Keep the
    # capacity fallback, but honor the task plan before choosing by size.
    candidates = sorted(blocks, key=lambda item: (
        (item.model, item.name) not in preferred_gpu,
        -item.size, item.model, item.name))
    chosen: set[Key] = set()
    used = 0
    for block in candidates:
        if used >= needed:
            return chosen
        if block.size <= free_gpu - used:
            chosen.add((block.model, block.name))
            used += block.size
    if used >= needed:
        return chosen

    # Each reachable total records the previous total and the last block.
    # Snapshotting keys for each block prevents choosing it more than once.
    states: dict[int, tuple[int, int] | None] = {0: None}
    visits = 0
    for index, block in enumerate(candidates):
        visits += len(states)
        if visits > 2_000_000:
            raise BufferError("tiered placement search limit exceeded")
        for total in tuple(states):
            target = total + block.size
            if target > free_gpu or target in states:
                continue
            states[target] = (total, index)
            if target >= needed:
                result: set[Key] = set()
                while target:
                    step = states[target]
                    assert step is not None
                    previous, picked = step
                    selected = candidates[picked]
                    result.add((selected.model, selected.name))
                    target = previous
                return result
            if len(states) > 65_536:
                raise BufferError("tiered placement search limit exceeded")
    raise BufferError("tiered placement cannot fit host blocks")


def plan_tiered_tasks(tasks: list[Task], ram_bytes: int,
                      gpu_bytes: int, chunk_bytes: int | None = None) -> TieredPlan:
    """Place each selected block exclusively in RAM or GPU memory.

    Device blocks use RAM briefly for upload and integrity verification.
    The peak temporary allocation is bounded by the transfer RAM budget.
    GPU choices use the same per-model fairness and task heat ranking as
    plan_tasks.
    """
    if not tasks or ram_bytes < 0 or gpu_bytes < 0:
        raise ValueError("empty task batch or negative memory budget")
    if chunk_bytes is not None and (type(chunk_bytes) is not int or chunk_bytes <= 0
                                    or chunk_bytes > ram_bytes):
        raise ValueError("invalid streaming chunk budget")
    virtual_ram = sum(demand.block.size for task in tasks for demand in task.blocks)
    base = plan_tasks(tasks, virtual_ram, gpu_bytes)
    blocks = base.ordered_blocks
    gpu_keys = {(block.model, block.name) for block in blocks
                if block.size > ram_bytes}
    used_gpu = sum(block.size for block in blocks
                   if (block.model, block.name) in gpu_keys)
    if used_gpu > gpu_bytes:
        raise BufferError("mandatory device blocks exceed GPU budget")
    host_bytes = sum(block.size for block in blocks
                     if (block.model, block.name) not in gpu_keys)
    # First make the host footprint fit. A block larger than RAM must live on
    # the device even if its demand estimate is low. A bounded exact fallback
    # avoids rejecting feasible combinations after largest-first gets stuck.
    optional = tuple(block for block in blocks
                     if (block.model, block.name) not in gpu_keys)
    relief = _host_relief(optional, host_bytes - ram_bytes, gpu_bytes - used_gpu,
                          frozenset(base.preferred_gpu))
    gpu_keys.update(relief)
    moved = sum(block.size for block in optional
                if (block.model, block.name) in relief)
    used_gpu += moved
    host_bytes -= moved
    if host_bytes > ram_bytes:
        raise BufferError("tiered placement cannot fit host blocks")
    for block in blocks:
        key = (block.model, block.name)
        if (key in base.preferred_gpu and key not in gpu_keys and
                block.size <= gpu_bytes - used_gpu):
            gpu_keys.add(key)
            used_gpu += block.size
    gpu = tuple(block for block in base.ordered_blocks
                if (block.model, block.name) in gpu_keys)
    host = tuple(block for block in base.ordered_blocks
                 if (block.model, block.name) not in gpu_keys)
    host_bytes = sum(block.size for block in host)
    transfer_bytes = max((min(block.size, chunk_bytes) if chunk_bytes is not None
                          else block.size for block in gpu), default=0)
    if host_bytes > ram_bytes or transfer_bytes > ram_bytes:
        raise BufferError("tiered placement exceeds RAM or transfer budget")
    return TieredPlan(gpu, host, host_bytes, sum(block.size for block in gpu),
                      transfer_bytes, base.models)


class Preparation:
    def __init__(self, pool: ModelPool, plan: TaskPlan,
                 futures: tuple[Future[Key], ...]):
        self.pool, self.plan, self.futures = pool, plan, futures

    def wait(self, timeout: float | None = None) -> StagingResult:
        """Wait for all reads and attempt preferred GPU promotions.

        This result is an instantaneous snapshot, not an inference lease.
        Consumers must lease blocks for the full duration of their use.
        """
        if timeout is not None and (not isfinite(timeout) or timeout < 0):
            raise ValueError("invalid timeout")
        deadline = None if timeout is None else monotonic() + timeout
        failure = None
        for future in self.futures:
            try:
                future.result(timeout=None if deadline is None else max(0, deadline - monotonic()))
            except FutureTimeoutError:
                raise
            except BaseException as error:
                # Another block in this batch may still be loading. Drain
                # its future before releasing the batch's admission pins so
                # a following request does not race pending allocations.
                if failure is None:
                    failure = error
        if failure is not None:
            raise failure
        preferred = set(self.plan.preferred_gpu)
        with ExitStack() as leases:
            for block in self.plan.ordered_blocks:
                key = (block.model, block.name)
                if key in preferred:
                    leases.enter_context(self.pool.lease(*key))
            for block in self.plan.ordered_blocks:
                if (block.model, block.name) in preferred:
                    self.pool.promote(block.model, block.name)
            actual = []
            ram_only = []
            for block in self.plan.ordered_blocks:
                key = (block.model, block.name)
                with self.pool.lease(*key) as resident:
                    (actual if resident.device_handle is not None else ram_only).append(key)
            return StagingResult(self.plan.preferred_gpu, tuple(sorted(actual)),
                                 tuple(sorted(ram_only)))


def prepare_tasks(pool: ModelPool, tasks: list[Task]) -> Preparation:
    """Dispatch independent file reads without serially awaiting a model."""
    plan = plan_tasks(tasks, pool.ledger.capacity["ram"], pool.ledger.capacity["gpu"])
    preferred = set(plan.preferred_gpu)
    futures = tuple(pool.stage(block, prefer_gpu=(block.model, block.name) in preferred)
                    for block in plan.ordered_blocks)
    return Preparation(pool, plan, futures)


@contextmanager
def use_tasks(pool: ModelPool, tasks: list[Task], timeout: float | None = None):
    """Prepare and retain every required block for a multi-model request.

    The batch is pinned before I/O starts and stays pinned until context exit.
    Consumers can safely use each exposed host copy or device handle while
    inside the context. No inference kernel is provided by this module.
    """
    plan = plan_tasks(tasks, pool.ledger.capacity["ram"], pool.ledger.capacity["gpu"])
    with pool.stage_many_pinned(plan.ordered_blocks, frozenset(plan.preferred_gpu)) as futures:
        placement = Preparation(pool, plan, futures).wait(timeout)
        with ExitStack() as leases:
            blocks = {(block.model, block.name): leases.enter_context(
                pool.lease(block.model, block.name)) for block in plan.ordered_blocks}
            yield TaskSession(placement, blocks)


@contextmanager
def _stage_tiered_plan(pool: ModelPool, plan: TieredPlan,
                       chunk_bytes: int | None):
    leases = ExitStack()
    # Close a partially staged batch while admission is still held. Its own
    # pin releases must not wake the request's capacity-wait retry loop.
    with pool.admission():
        try:
            # Start host reads alongside device reads when both temporary
            # footprints fit. Host pins prevent eviction during transfer.
            ram_capacity = pool.ledger.capacity["ram"]
            stream_workers = min(pool.workers, len(plan.gpu_only), ram_capacity)
            with pool._lock:
                # Count existing reservations as busy even if the request's
                # own plan would fit in an otherwise empty pool. Prefer the
                # sequential path when current headroom is uncertain.
                free_ram_now = pool.ledger.available("ram")
            streamed_only = bool(chunk_bytes is not None and plan.gpu_only and
                                 all(block.size > ram_capacity for block in plan.gpu_only))
            ordinary_only = bool(plan.gpu_only and
                                 all(block.size <= ram_capacity for block in plan.gpu_only))
            transfer_room = ram_capacity - plan.steady_ram_bytes
            overlap = bool(plan.ram_only and (
                streamed_only and plan.steady_ram_bytes + stream_workers <= free_ram_now
                or ordinary_only and transfer_room > 0 and
                plan.steady_ram_bytes + max(block.size for block in plan.gpu_only)
                <= free_ram_now))
            group_limit = transfer_room if overlap and ordinary_only else ram_capacity
            futures = (leases.enter_context(pool.stage_many_pinned(plan.ram_only))
                       if overlap else None)
            group: list[ModelBlock] = []
            group_bytes = 0
            streamed: list[ModelBlock] = []
            for block in plan.gpu_only:
                if block.size > pool.ledger.capacity["ram"]:
                    if group:
                        leases.enter_context(pool.stage_device_only_many(tuple(group)))
                        group, group_bytes = [], 0
                    assert chunk_bytes is not None
                    streamed.append(block)
                    if len(streamed) >= min(pool.workers, pool.ledger.capacity["ram"]):
                        leases.enter_context(pool.stage_streamed_device_only_many(
                            tuple(streamed), chunk_bytes))
                        streamed = []
                    continue
                if streamed:
                    assert chunk_bytes is not None
                    leases.enter_context(pool.stage_streamed_device_only_many(
                        tuple(streamed), chunk_bytes))
                    streamed = []
                if group and group_bytes + block.size > group_limit:
                    leases.enter_context(pool.stage_device_only_many(tuple(group)))
                    group, group_bytes = [], 0
                group.append(block)
                group_bytes += block.size
            if streamed:
                assert chunk_bytes is not None
                leases.enter_context(pool.stage_streamed_device_only_many(
                    tuple(streamed), chunk_bytes))
            if group:
                leases.enter_context(pool.stage_device_only_many(tuple(group)))
            if futures is None:
                futures = leases.enter_context(pool.stage_many_pinned(plan.ram_only))
            failure = None
            for future in futures:
                try:
                    future.result()
                except BaseException as error:
                    if failure is None:
                        failure = error
            if failure is not None:
                raise failure
            blocks = {(block.model, block.name): leases.enter_context(
                pool.lease(block.model, block.name))
                for block in (*plan.gpu_only, *plan.ram_only)}
            actual = tuple(sorted(key for key, resident in blocks.items()
                                  if resident.device_handle is not None))
            host = tuple(sorted(key for key, resident in blocks.items()
                                if resident.device_handle is None))
            session = TaskSession(StagingResult(tuple(sorted(
                (block.model, block.name) for block in plan.gpu_only)), actual, host),
                                  blocks)
        except BaseException:
            leases.close()
            raise
    try:
        yield session
    finally:
        leases.close()


@contextmanager
def use_tiered_tasks(pool: ModelPool, tasks: list[Task],
                     wait_timeout: float = 0.0, chunk_bytes: int | None = None):
    """Keep a tiered multi-model request resident, optionally waiting for room.

    The wait applies only to admission failures caused by busy resources;
    malformed metadata, read failures and device errors still fail promptly.
    GPU-only blocks expose handles without host bytes. A separate device
    execution backend is required to consume those handles.
    """
    if not isfinite(wait_timeout) or wait_timeout < 0:
        raise ValueError("invalid tiered admission timeout")
    plan = plan_tiered_tasks(tasks, pool.ledger.capacity["ram"],
                             pool.ledger.capacity["gpu"], chunk_bytes)
    if plan.gpu_only and pool._device is None:
        raise RuntimeError("device adapter required for tiered placement")
    deadline = monotonic() + wait_timeout
    while True:
        epoch = pool.capacity_epoch()
        admitted = False
        try:
            with _stage_tiered_plan(pool, plan, chunk_bytes) as session:
                admitted = True
                yield session
            return
        except BufferError as error:
            if admitted or wait_timeout == 0:
                raise
            remaining = deadline - monotonic()
            if remaining <= 0 or not pool.wait_for_capacity_change(epoch, remaining):
                raise TimeoutError("tiered admission timed out") from error
