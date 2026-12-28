"""Bounded two-model CPU reference for one Qwen35 sparse feed-forward layer.

Each routed expert and the shared expert are evaluated from verified GGUF row
windows under a shared per-phase RAM limit. This is only the MoE subgraph:
attention, recurrent state, residuals and token generation are outside scope.
"""

from dataclasses import dataclass
from math import exp, fsum, isfinite
from os import stat

from .cpu_reference import silu
from .gguf_expert import execute_selected_experts
from .gguf_index import GGUFIndex
from .gguf_matrix import (MAX_MATRIX_ELEMENTS, GGUFMatrix, SUPPORTED_CPU_TYPES,
                          matrix_rows_from_index)
from .gguf_router import route_expert_candidates
from .multimodel import ModelPool
from .streaming import MAX_WINDOWS, ModelSequence, stream_model_windows
from .task_placement import Demand


@dataclass(frozen=True)
class MoEBatchResult:
    outputs: tuple[tuple[float, ...], ...]
    selected_ids: tuple[tuple[int, ...], ...]
    routing_weights: tuple[tuple[float, ...], ...]
    shared_gates: tuple[float, ...]
    routed_nonzero: tuple[int, ...]
    shared_nonzero: tuple[int, ...]
    windows: int
    verified_bytes: int
    ram_budget_bytes: int
    prefetched_windows: int


def _selected_weights(values: tuple[float, ...]) -> tuple[float, ...]:
    """Normalize selected raw logits without underflowing the full softmax."""
    if not values or any(not isfinite(value) for value in values):
        raise ValueError("invalid selected router logits")
    pivot = max(values)
    scaled = tuple(exp(value - pivot) for value in values)
    total = fsum(scaled)
    return tuple(value / total for value in scaled)


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + exp(-value))
    scaled = exp(value)
    return scaled / (1.0 + scaled)


def _shared_experts(indices: tuple[GGUFIndex, ...],
                    vectors: tuple[tuple[float, ...], ...], layer: int
                    ) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...],
                               int, int, int, int]:
    """Evaluate 1D gate and 2D gate/up/down with bounded shared windows."""
    prefix = f"blk.{layer}."
    names = tuple(prefix + suffix for suffix in (
        "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight",
        "ffn_up_shexp.weight", "ffn_down_shexp.weight"))
    layouts = []
    for index, vector in zip(indices, vectors):
        tensors = {tensor.name: tensor for tensor in index.tensors}
        if any(name not in tensors for name in names):
            raise ValueError("missing shared expert tensor")
        score, gate, up, down = (tensors[name] for name in names)
        width = len(vector)
        if (len(score.dimensions) not in (1, 2) or
                score.dimensions not in ((width,), (width, 1)) or
                len(gate.dimensions) != 2 or gate.dimensions != up.dimensions or
                gate.dimensions[0] != width):
            raise ValueError("invalid shared expert shape")
        hidden = gate.dimensions[1]
        if (down.dimensions != (hidden, width) or
                not 1 <= width <= MAX_MATRIX_ELEMENTS or
                not 1 <= hidden <= MAX_MATRIX_ELEMENTS or
                any(tensor.type_code not in SUPPORTED_CPU_TYPES or
                    not tensor.exact_payload_size for tensor in
                    (score, gate, up, down))):
            raise ValueError("unsupported shared expert layout")
        layouts.append((width, hidden))
    if len(set(layouts)) != 1:
        raise ValueError("shared experts need matching dimensions")
    width, hidden = layouts[0]
    gate_rows = MAX_MATRIX_ELEMENTS // width
    down_rows = MAX_MATRIX_ELEMENTS // hidden
    gate_windows = (hidden + gate_rows - 1) // gate_rows
    window_count = 1 + gate_windows + (width + down_rows - 1) // down_rows
    if window_count > MAX_WINDOWS:
        raise ValueError("shared expert requires too many windows")
    by_model: list[list[tuple[GGUFMatrix, ...]]] = [[] for _ in indices]
    for position, index in enumerate(indices):
        gate_tensor = next(t for t in index.tensors if t.name == names[0])
        by_model[position].append((GGUFMatrix(index.block(f"model-{position}", names[0]),
                                               1, width, gate_tensor.type_code),))
    for start in range(0, hidden, gate_rows):
        for position, index in enumerate(indices):
            by_model[position].append(tuple(matrix_rows_from_index(
                index, f"model-{position}", name, start,
                min(gate_rows, hidden - start)) for name in names[1:3]))
    for start in range(0, width, down_rows):
        for position, index in enumerate(indices):
            by_model[position].append((matrix_rows_from_index(
                index, f"model-{position}", names[3], start,
                min(down_rows, width - start)),))
    sequences = tuple(ModelSequence(f"model-{position}", tuple(
        tuple(Demand(matrix.block, 1.0) for matrix in matrices)
        for matrices in model_windows))
        for position, model_windows in enumerate(by_model))
    max_window_bytes = max(sum(matrix.block.size for model_windows in by_model
                               for matrix in model_windows[number])
                           for number in range(window_count))
    ram_budget = 2 * max_window_bytes
    verified_bytes = sum(matrix.block.size for model_windows in by_model
                         for matrices in model_windows for matrix in matrices)
    gates = [[0.0] * hidden for _ in indices]
    ups = [[0.0] * hidden for _ in indices]
    outputs = [[0.0] * width for _ in indices]
    scores = [0.0] * len(indices)
    prefetched = 0
    with ModelPool(ram_budget, 0, workers=min(4, len(indices) * 2)) as pool:
        with stream_model_windows(pool, sequences) as windows:
            for window in windows:
                number = window.index
                prefetched += window.prefetched_blocks > 0
                for position, model_windows in enumerate(by_model):
                    matrices = model_windows[number]
                    values = []
                    for matrix in matrices:
                        resident = window.session.blocks[(matrix.block.model,
                                                          matrix.block.name)]
                        vector = (vectors[position] if number <= gate_windows else
                                  tuple(silu(gate) * up for gate, up in
                                        zip(gates[position], ups[position])))
                        values.append(matrix.matvec(resident, vector))
                    if number == 0:
                        scores[position] = values[0][0]
                    elif number <= gate_windows:
                        start = (number - 1) * gate_rows
                        gates[position][start:start + len(values[0])] = values[0]
                        ups[position][start:start + len(values[1])] = values[1]
                    else:
                        start = (number - gate_windows - 1) * down_rows
                        outputs[position][start:start + len(values[0])] = values[0]
                pool.ledger.check()
        pool.ledger.check()
    if any(not isfinite(value) for output in outputs for value in output):
        raise ValueError("nonfinite shared expert output")
    weights = tuple(_sigmoid(value) for value in scores)
    return (tuple(tuple(output) for output in outputs), weights, window_count,
            verified_bytes, ram_budget, prefetched)


def execute_qwen35_moe_subgraph(indices: tuple[GGUFIndex, ...],
                                vectors: tuple[tuple[float, ...], ...],
                                layer: int, top_k: int) -> MoEBatchResult:
    """Run selected experts plus sigmoid-gated shared expert for 2+ models.

    A phase owns at most its published logical RAM budget. Different phases
    release their pool before continuing; this does not prove a persistent
    whole-model resident plan or simultaneous token generation.
    """
    if (len(indices) < 2 or len(indices) != len(vectors) or
            any(index.architecture != "qwen35moe" for index in indices) or
            len({(info.st_dev, info.st_ino) for info in
                 (stat(index.path) for index in indices)}) != len(indices)):
        raise ValueError("two distinct qwen35moe model files required")
    routed = route_expert_candidates(indices, vectors, layer, top_k)
    weights = tuple(_selected_weights(logits) for logits in routed.selected_logits)
    outputs = [[0.0] * len(vector) for vector in vectors]
    routed_nonzero = [0] * len(indices)
    windows, verified_bytes, peak_ram, prefetch = (
        routed.windows, routed.verified_bytes, routed.ram_budget_bytes,
        routed.prefetched_windows)
    for rank in range(top_k):
        result = execute_selected_experts(indices,
                                          tuple(ids[rank] for ids in routed.selected_ids),
                                          vectors, layer)
        windows += result.windows
        verified_bytes += result.verified_bytes
        peak_ram = max(peak_ram, result.ram_budget_bytes)
        prefetch += result.prefetched_windows
        for position, vector in enumerate(result.outputs):
            routed_nonzero[position] += sum(value != 0.0 for value in vector)
            for column, value in enumerate(vector):
                outputs[position][column] += weights[position][rank] * value
    shared, gates, shared_windows, shared_bytes, shared_ram, shared_prefetch = (
        _shared_experts(indices, vectors, layer))
    windows += shared_windows
    verified_bytes += shared_bytes
    peak_ram = max(peak_ram, shared_ram)
    prefetch += shared_prefetch
    for position, vector in enumerate(shared):
        for column, value in enumerate(vector):
            outputs[position][column] += gates[position] * value
    if any(not isfinite(value) for output in outputs for value in output):
        raise ValueError("nonfinite MoE output")
    return MoEBatchResult(tuple(tuple(output) for output in outputs),
                          routed.selected_ids, weights, gates,
                          tuple(routed_nonzero),
                          tuple(sum(value != 0.0 for value in output)
                                for output in shared),
                          windows, verified_bytes, peak_ram, prefetch)
