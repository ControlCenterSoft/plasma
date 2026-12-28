"""Bounded multi-model CPU reference for final norm and selected LM-head rows.

The caller supplies final hidden states. Only requested vocabulary rows are
evaluated; these partial scores cannot select a real next token.
"""

from dataclasses import dataclass
from math import isfinite
from os import stat
from struct import iter_unpack

from .gguf_index import GGUFIndex
from .gguf_matrix import (MAX_MATRIX_ELEMENTS, SUPPORTED_CPU_TYPES,
                          matrix_rows_from_index)
from .multimodel import ModelPool
from .qwen35_residual import _rms_norm
from .task_placement import Demand, Task, use_tasks


MAX_MODELS = 8
MAX_CANDIDATES = 32


@dataclass(frozen=True)
class HeadResult:
    logits: tuple[tuple[float, ...], ...]
    candidate_ids: tuple[tuple[int, ...], ...]
    windows: int
    parallel_windows: int
    verified_weight_bytes: int
    peak_logical_ram_budget_bytes: int


def selected_output_logits(indices: tuple[GGUFIndex, ...],
                           hidden: tuple[tuple[float, ...], ...],
                           candidates: tuple[tuple[int, ...], ...],
                           epsilon: float) -> HeadResult:
    """Normalize each supplied vector, then dot only its chosen output rows.

    The normalization and output-row phases each use a shared, independent
    pool. Their peak budgets are not summed; Python result vectors are not
    included in staged-weight RAM accounting.
    """
    if (not 2 <= len(indices) <= MAX_MODELS or
            len(hidden) != len(indices) or len(candidates) != len(indices) or
            any(index.architecture != "qwen35moe" for index in indices) or
            type(epsilon) not in (int, float) or not isfinite(epsilon) or
            not 0 < epsilon <= 1):
        raise ValueError("invalid multi-model LM-head request")
    identity = [(info.st_dev, info.st_ino)
                for info in (stat(index.path) for index in indices)]
    if len(set(identity)) != len(indices):
        raise ValueError("LM-head files must be distinct")

    norm_blocks = []
    encodings = []
    for position, (index, vector, ids) in enumerate(zip(indices, hidden, candidates)):
        tensors = {tensor.name: tensor for tensor in index.tensors}
        norm, projection = tensors.get("output_norm.weight"), tensors.get("output.weight")
        if (norm is None or projection is None or len(norm.dimensions) != 1 or
                not norm.exact_payload_size or norm.type_code not in (0, 1) or
                len(projection.dimensions) != 2 or not projection.exact_payload_size or
                projection.type_code not in SUPPORTED_CPU_TYPES):
            raise ValueError("unsupported Qwen35 LM-head layout")
        width, vocabulary = projection.dimensions
        if (not 1 <= width <= MAX_MATRIX_ELEMENTS or norm.dimensions != (width,) or
                len(vector) != width or any(not isfinite(value) for value in vector)
                or type(ids) is not tuple or not 1 <= len(ids) <= MAX_CANDIDATES or
                any(type(token_id) is not int or not 0 <= token_id < vocabulary
                    for token_id in ids) or len(set(ids)) != len(ids)):
            raise ValueError("invalid Qwen35 LM-head vector or candidate IDs")
        norm_blocks.append(index.block(f"model-{position}", "output_norm.weight"))
        encodings.append("<f" if norm.type_code == 0 else "<e")

    norm_budget = sum(block.size for block in norm_blocks)
    norm_tasks = [Task(f"head-norm-{number}", block.model,
                       (Demand(block, 1.0),))
                  for number, block in enumerate(norm_blocks)]
    normalized = []
    with ModelPool(norm_budget, 0, workers=min(len(indices), MAX_MODELS)) as pool:
        with use_tasks(pool, norm_tasks) as session:
            for block, vector, encoding in zip(norm_blocks, hidden, encodings):
                data = session.blocks[(block.model, block.name)].data
                if data is None or len(data) != block.size:
                    raise RuntimeError("verified output norm bytes unavailable")
                weights = tuple(value for value, in iter_unpack(encoding, data))
                normalized.append(_rms_norm(vector, weights, epsilon))
            pool.ledger.check()
        pool.ledger.check()

    first_rows = tuple(matrix_rows_from_index(index, f"model-{number}",
                                              "output.weight", ids[0], 1)
                       for number, (index, ids) in enumerate(zip(indices, candidates)))
    row_budget = sum(matrix.block.size for matrix in first_rows)
    logits: list[list[float]] = [[] for _ in indices]
    verified = norm_budget
    parallel = 0
    windows = max(map(len, candidates))
    with ModelPool(row_budget, 0, workers=min(len(indices), MAX_MODELS)) as pool:
        for position in range(windows):
            rows = []
            for number, (index, ids) in enumerate(zip(indices, candidates)):
                if position < len(ids):
                    matrix = matrix_rows_from_index(index, f"model-{number}",
                                                    "output.weight", ids[position], 1)
                    rows.append((number, matrix))
                    verified += matrix.block.size
            tasks = [Task(f"head-row-{number}-{position}", matrix.block.model,
                          (Demand(matrix.block, 1.0),))
                     for number, matrix in rows]
            with use_tasks(pool, tasks) as session:
                for number, matrix in rows:
                    resident = session.blocks[(matrix.block.model, matrix.block.name)]
                    logits[number].append(matrix.matvec(resident, normalized[number])[0])
                pool.ledger.check()
            parallel += len(rows) >= 2
        pool.ledger.check()
    return HeadResult(tuple(tuple(values) for values in logits), candidates,
                      windows + 1, parallel, verified, max(norm_budget, row_budget))
