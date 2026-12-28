"""Bounded CPU execution of selected 3D GGUF experts from several models.

This evaluates gate/up/down for one expert per model with verified row windows.
It is a feed-forward subgraph, not model routing or token generation.
"""

from dataclasses import dataclass
from math import isfinite
from os import stat

from .cpu_reference import silu
from .gguf_index import GGUFIndex
from .gguf_matrix import (MAX_MATRIX_ELEMENTS, SUPPORTED_CPU_TYPES, GGUFMatrix,
                          matrix_expert_rows_from_index)
from .multimodel import ModelPool
from .streaming import MAX_WINDOWS, ModelSequence, stream_model_windows
from .task_placement import Demand


@dataclass(frozen=True)
class ExpertBatchResult:
    outputs: tuple[tuple[float, ...], ...]
    gate_nonzero: tuple[int, ...]
    up_nonzero: tuple[int, ...]
    hidden_nonzero: tuple[int, ...]
    windows: int
    verified_bytes: int
    ram_budget_bytes: int
    prefetched_windows: int


def execute_selected_experts(indices: tuple[GGUFIndex, ...],
                             expert_ids: tuple[int, ...],
                             vectors: tuple[tuple[float, ...], ...],
                             layer: int) -> ExpertBatchResult:
    """Stream complete selected experts while retaining only bounded rows.

    The models must share embedding and expert widths so each window can
    contain work from every model. Only known CPU matrix encodings are used.
    No tensor outside the selected expert's gate/up/down spans is hashed.
    """
    if (len(indices) < 2 or len(indices) != len(expert_ids) or
            len(indices) != len(vectors) or
            len({index.path for index in indices}) != len(indices) or
            type(layer) is not int or layer < 0):
        raise ValueError("two distinct models and aligned expert requests required")
    if len({(info.st_dev, info.st_ino) for info in
            (stat(index.path) for index in indices)}) != len(indices):
        raise ValueError("two distinct model files required")
    names = (f"blk.{layer}.ffn_gate_exps.weight",
             f"blk.{layer}.ffn_up_exps.weight",
             f"blk.{layer}.ffn_down_exps.weight")
    layouts = []
    for index, expert, vector in zip(indices, expert_ids, vectors):
        tensors = {tensor.name: tensor for tensor in index.tensors}
        if any(name not in tensors for name in names):
            raise ValueError("missing selected expert matrix")
        gate, up, down = (tensors[name] for name in names)
        if (len(gate.dimensions) != 3 or len(up.dimensions) != 3 or
                len(down.dimensions) != 3 or gate.dimensions != up.dimensions):
            raise ValueError("invalid selected expert shape")
        if any(tensor.type_code not in SUPPORTED_CPU_TYPES or
               not tensor.exact_payload_size for tensor in (gate, up, down)):
            raise ValueError("unsupported selected expert encoding")
        width, hidden, count = gate.dimensions
        if (down.dimensions != (hidden, width, count) or
                type(expert) is not int or not 0 <= expert < count or
                len(vector) != width or not vector or
                any(not isfinite(value) for value in vector)):
            raise ValueError("invalid selected expert request")
        layouts.append((width, hidden))
    if len(set(layouts)) != 1:
        raise ValueError("selected models need matching expert dimensions")
    width, hidden = layouts[0]
    gate_rows = MAX_MATRIX_ELEMENTS // width
    down_rows = MAX_MATRIX_ELEMENTS // hidden
    if gate_rows < 1 or down_rows < 1:
        raise ValueError("expert row exceeds CPU reference bound")
    phases = ((0, hidden, gate_rows), (1, width, down_rows))
    window_count = sum((length + rows - 1) // rows for _, length, rows in phases)
    if window_count > MAX_WINDOWS:
        raise ValueError("selected expert requires too many windows")
    # Every window has one or two independently verified slices per model.
    # The full matrices are never expanded into host RAM.
    by_model: list[list[tuple[GGUFMatrix, ...]]] = [[] for _ in indices]
    for phase, length, rows_per_window in phases:
        for start in range(0, length, rows_per_window):
            count = min(rows_per_window, length - start)
            for position, (index, expert) in enumerate(zip(indices, expert_ids)):
                names_for_phase = names[:2] if phase == 0 else names[2:]
                matrices = tuple(matrix_expert_rows_from_index(
                    index, f"model-{position}", name, expert, start, count)
                    for name in names_for_phase)
                by_model[position].append(matrices)
    sequences = tuple(ModelSequence(f"model-{position}", tuple(
        tuple(Demand(matrix.block, 1.0) for matrix in matrices)
        for matrices in windows))
        for position, windows in enumerate(by_model))
    max_window_bytes = max(sum(matrix.block.size
                               for windows in by_model for matrix in windows[number])
                           for number in range(window_count))
    ram_budget = 2 * max_window_bytes  # one active and one speculative window
    total_bytes = sum(matrix.block.size for windows in by_model
                      for matrices in windows for matrix in matrices)
    gates = [[0.0] * hidden for _ in indices]
    ups = [[0.0] * hidden for _ in indices]
    outputs = [[0.0] * width for _ in indices]
    gate_windows = (hidden + gate_rows - 1) // gate_rows
    prefetched = 0
    with ModelPool(ram_budget, 0, workers=min(4, len(indices) * 2)) as pool:
        with stream_model_windows(pool, sequences) as windows:
            for window in windows:
                number = window.index
                prefetched += window.prefetched_blocks > 0
                if number < gate_windows:
                    start = number * gate_rows
                else:
                    start = (number - gate_windows) * down_rows
                for position, model_windows in enumerate(by_model):
                    matrices = model_windows[number]
                    vector = (vectors[position] if number < gate_windows else
                              tuple(silu(gate) * up for gate, up in
                                    zip(gates[position], ups[position])))
                    for part, matrix in enumerate(matrices):
                        resident = window.session.blocks[(matrix.block.model,
                                                          matrix.block.name)]
                        values = matrix.matvec(resident, vector)
                        target = ((gates[position], ups[position])[part]
                                  if number < gate_windows else outputs[position])
                        target[start:start + len(values)] = values
                pool.ledger.check()
        pool.ledger.check()
    if any(not isfinite(value) for output in outputs for value in output):
        raise ValueError("nonfinite selected expert output")
    hidden_values = tuple(tuple(silu(gate) * up for gate, up in zip(g, u))
                          for g, u in zip(gates, ups))
    return ExpertBatchResult(tuple(tuple(output) for output in outputs),
                             tuple(sum(value != 0.0 for value in values)
                                   for values in gates),
                             tuple(sum(value != 0.0 for value in values)
                                   for values in ups),
                             tuple(sum(value != 0.0 for value in values)
                                   for values in hidden_values),
                             window_count, total_bytes, ram_budget, prefetched)
