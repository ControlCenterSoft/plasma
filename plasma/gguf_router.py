"""Bounded CPU router-logit calculation for several indexed GGUF models.

This selects candidate expert IDs from one linear gate per model. The raw
logits do not implement model-specific top-k weighting or a whole MoE layer.
"""

from dataclasses import dataclass
from math import isfinite
from os import stat

from .gguf_index import GGUFIndex
from .gguf_matrix import (MAX_MATRIX_ELEMENTS, SUPPORTED_CPU_TYPES, GGUFMatrix,
                          matrix_rows_from_index)
from .multimodel import ModelPool
from .streaming import MAX_WINDOWS, ModelSequence, stream_model_windows
from .task_placement import Demand


@dataclass(frozen=True)
class RouterBatchResult:
    logits: tuple[tuple[float, ...], ...]
    selected_ids: tuple[tuple[int, ...], ...]
    selected_logits: tuple[tuple[float, ...], ...]
    windows: int
    verified_bytes: int
    ram_budget_bytes: int
    prefetched_windows: int


def route_expert_candidates(indices: tuple[GGUFIndex, ...],
                            vectors: tuple[tuple[float, ...], ...],
                            layer: int, top_k: int) -> RouterBatchResult:
    """Evaluate every gate row without expanding any whole router matrix.

    Results rank *raw linear logits* by descending value, breaking exact
    ties by ascending expert ID. No softmax or model-specific routing policy
    is inferred from GGUF tensor shape alone.
    """
    if (len(indices) < 2 or len(indices) != len(vectors) or
            len({index.path for index in indices}) != len(indices) or
            type(layer) is not int or layer < 0 or
            type(top_k) is not int or top_k < 1):
        raise ValueError("two distinct models and aligned router inputs required")
    if len({(info.st_dev, info.st_ino) for info in
            (stat(index.path) for index in indices)}) != len(indices):
        raise ValueError("two distinct model files required")
    name = f"blk.{layer}.ffn_gate_inp.weight"
    layouts = []
    for index, vector in zip(indices, vectors):
        tensor = next((entry for entry in index.tensors if entry.name == name), None)
        if (tensor is None or len(tensor.dimensions) != 2 or
                tensor.type_code not in SUPPORTED_CPU_TYPES or
                not tensor.exact_payload_size):
            raise ValueError("unsupported GGUF router tensor")
        width, experts = tensor.dimensions
        if (not 1 <= width <= MAX_MATRIX_ELEMENTS or not 1 <= experts <= 4096 or
                len(vector) != width or
                any(not isfinite(value) for value in vector)):
            raise ValueError("invalid GGUF router request")
        layouts.append((width, experts))
    if len(set(layouts)) != 1:
        raise ValueError("router models need matching dimensions")
    width, experts = layouts[0]
    if top_k > experts:
        raise ValueError("top_k exceeds expert count")
    rows = MAX_MATRIX_ELEMENTS // width
    windows_count = (experts + rows - 1) // rows
    if windows_count > MAX_WINDOWS:
        raise ValueError("router requires too many windows")
    by_model: list[list[GGUFMatrix]] = [[] for _ in indices]
    for start in range(0, experts, rows):
        count = min(rows, experts - start)
        for position, index in enumerate(indices):
            by_model[position].append(matrix_rows_from_index(
                index, f"model-{position}", name, start, count))
    sequences = tuple(ModelSequence(f"model-{position}", tuple(
        (Demand(matrix.block, 1.0),) for matrix in matrices))
        for position, matrices in enumerate(by_model))
    max_window_bytes = max(sum(matrices[window].block.size for matrices in by_model)
                           for window in range(windows_count))
    ram_budget = 2 * max_window_bytes
    verified_bytes = sum(matrix.block.size for matrices in by_model
                         for matrix in matrices)
    logits = [[0.0] * experts for _ in indices]
    prefetched = 0
    with ModelPool(ram_budget, 0, workers=min(4, len(indices) * 2)) as pool:
        with stream_model_windows(pool, sequences) as windows:
            for window in windows:
                prefetched += window.prefetched_blocks > 0
                start = window.index * rows
                for position, matrices in enumerate(by_model):
                    matrix = matrices[window.index]
                    resident = window.session.blocks[(matrix.block.model,
                                                      matrix.block.name)]
                    values = matrix.matvec(resident, vectors[position])
                    logits[position][start:start + len(values)] = values
                pool.ledger.check()
        pool.ledger.check()
    if any(not isfinite(value) for values in logits for value in values):
        raise ValueError("nonfinite GGUF router logit")
    selected = tuple(tuple(sorted(range(experts), key=lambda expert:
                                   (-values[expert], expert))[:top_k])
                     for values in logits)
    frozen_logits = tuple(tuple(values) for values in logits)
    return RouterBatchResult(frozen_logits, selected,
                             tuple(tuple(values[expert] for expert in ids)
                                   for values, ids in zip(logits, selected)),
                             windows_count, verified_bytes, ram_budget, prefetched)
