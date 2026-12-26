"""Bounded CPU reference execution over the shared multi-model weight pool.

This verifies the path from independent file blocks to a routed tensor result.
It is a small FP32-weight reference, not a tokenizer or LLM decode engine.
Device copies remain residency experiments; all arithmetic runs on the CPU.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import isfinite
from struct import unpack

from .cpu_reference import feedforward, softmax
from .multimodel import ModelBlock, ModelPool, Resident
from .task_placement import Demand, StagingResult, Task, use_tasks


MAX_MATRIX_ELEMENTS = 4096


@dataclass(frozen=True)
class ReferenceExpert:
    gate: ModelBlock
    up: ModelBlock
    down: ModelBlock
    width: int
    hidden: int


@dataclass(frozen=True)
class ReferenceRequest:
    identifier: str
    model: str
    vector: tuple[float, ...]
    logits: tuple[float, ...]
    experts: tuple[ReferenceExpert, ...]
    top_k: int
    heat: float = 1.0


@dataclass(frozen=True)
class ReferenceBatchResult:
    outputs: tuple[tuple[str, tuple[float, ...]], ...]
    placement: StagingResult


def _selected(request: ReferenceRequest) -> tuple[tuple[int, float], ...]:
    if (not request.identifier or not request.model or not request.vector
            or not request.experts or len(request.logits) != len(request.experts)
            or not 1 <= request.top_k <= len(request.experts)
            or not isfinite(request.heat) or request.heat < 0
            or any(not isfinite(value) for value in request.vector)):
        raise ValueError("invalid reference request")
    probabilities = softmax(list(request.logits))
    keys: set[tuple[str, str]] = set()
    for expert in request.experts:
        if expert.width != len(request.vector) or expert.hidden <= 0:
            raise ValueError("invalid expert shape")
        for block, elements in ((expert.gate, expert.width * expert.hidden),
                                (expert.up, expert.width * expert.hidden),
                                (expert.down, expert.hidden * expert.width)):
            ModelPool._validate(block)
            key = (block.model, block.name)
            if (block.model != request.model or block.size != elements * 4
                    or elements > MAX_MATRIX_ELEMENTS or key in keys):
                raise ValueError("invalid reference matrix block")
            keys.add(key)
    indices = sorted(range(len(request.experts)),
                     key=lambda index: (-probabilities[index], index))[:request.top_k]
    total = sum(probabilities[index] for index in indices)
    return tuple((index, probabilities[index] / total) for index in indices)


def _matrix(block: ModelBlock, rows: int, cols: int,
            residents: dict[tuple[str, str], Resident]) -> list[list[float]]:
    data = residents[(block.model, block.name)].data
    values = unpack(f"<{rows * cols}f", data)
    if any(not isfinite(value) for value in values):
        raise ValueError("nonfinite reference weight")
    return [list(values[index * cols:(index + 1) * cols]) for index in range(rows)]


def _execute(request: ReferenceRequest, selected: tuple[tuple[int, float], ...],
             residents: dict[tuple[str, str], Resident]) -> tuple[str, tuple[float, ...]]:
    output = [0.0] * len(request.vector)
    for index, probability in selected:
        expert = request.experts[index]
        matrices = (_matrix(expert.gate, expert.hidden, expert.width, residents),
                    _matrix(expert.up, expert.hidden, expert.width, residents),
                    _matrix(expert.down, expert.width, expert.hidden, residents))
        values = feedforward(list(request.vector), *matrices)
        for position, value in enumerate(values):
            output[position] += probability * value
    if any(not isfinite(value) for value in output):
        raise ValueError("nonfinite reference output")
    return request.identifier, tuple(output)


def execute_reference_batch(pool: ModelPool, requests: tuple[ReferenceRequest, ...],
                            workers: int = 2) -> ReferenceBatchResult:
    """Stage selected matrices together, then compute independent requests.

    All selected blocks stay pinned until every worker completes, including
    failure paths. A missing or corrupt unselected expert is never read.
    """
    if not requests or workers < 1:
        raise ValueError("empty batch or invalid worker count")
    if len({request.identifier for request in requests}) != len(requests):
        raise ValueError("duplicate request identifier")
    selections = tuple(_selected(request) for request in requests)
    tasks = []
    for request, selected in zip(requests, selections):
        demands = tuple(Demand(block, request.heat * probability)
                        for index, probability in selected
                        for block in (request.experts[index].gate,
                                      request.experts[index].up,
                                      request.experts[index].down))
        tasks.append(Task(request.identifier, request.model, demands))
    with use_tasks(pool, tasks) as session:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            outputs = tuple(executor.map(
                lambda pair: _execute(pair[0], pair[1], session.blocks),
                zip(requests, selections)))
        return ReferenceBatchResult(outputs, session.placement)
