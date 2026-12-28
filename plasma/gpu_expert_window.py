"""Bounded two-checkpoint expert gate execution on resident quantized GPU rows.

This evaluates a small output window for externally supplied hidden vectors.
It is a partial matrix operator, not a routed expert or a language-model step.
"""

import ctypes
from math import isclose, isfinite
from os import stat

from .gguf_matrix import matrix_expert_rows_from_index
from .multimodel import ModelPool
from .task_placement import Demand, Task, use_tasks


def _prepare_gate_rows(indices, experts, vectors, models, layer, first_row, rows):
    """Select independently verified rows for up to eight model/row pairs."""
    count = len(indices)
    if (not 2 <= count <= 8 or count != len(experts) or count != len(vectors)
            or count != len(models) or len(set(models)) != count
            or type(layer) is not int or layer < 0
            or type(first_row) is not int or first_row < 0
            or type(rows) is not int or not 1 <= rows <= 4
            or count * rows > 8):
        raise ValueError("2-8 model inputs and at most eight expert rows required")
    identities = [(stat(index.path).st_dev, stat(index.path).st_ino)
                  for index in indices]
    if len(set(identities)) != count:
        raise ValueError("distinct model files required")
    for expert in experts:
        if type(expert) is not int or expert < 0:
            raise ValueError("invalid expert ID")

    matrices = tuple(tuple(matrix_expert_rows_from_index(
        index, model, f"blk.{layer}.ffn_gate_exps.weight", expert,
        first_row + offset, 1) for offset in range(rows))
        for index, model, expert in zip(indices, models, experts))
    width = matrices[0][0].cols
    if (width > 4096 or any(matrix.cols != width or
                           matrix.type_code not in (8, 23)
                           for group in matrices for matrix in group)):
        raise ValueError("aligned Q8_0/IQ4_XS gate rows of equal width required")
    if any(len(vector) != width for vector in vectors):
        raise ValueError("hidden vector width differs from expert gate")
    try:
        inputs = tuple(tuple(ctypes.c_float(value).value for value in vector)
                       for vector in vectors)
    except (TypeError, OverflowError) as error:
        raise ValueError("invalid hidden vector") from error
    if any(not isfinite(value) for vector in inputs for value in vector):
        raise ValueError("nonfinite F32 hidden vector")
    return matrices, inputs


def execute_gate_window(indices, experts, vectors, device, *, layer=0,
                        first_row=0, rows=4):
    """Keep up to four selected gate rows per model pinned during two GPU calls.

    The two files and output rows must be independent. Host bytes are verified
    by the GGUF index and again by ModelPool staging. The caller owns `device`.
    """
    if len(indices) != 2:
        raise ValueError("two model inputs required for resident gate probe")
    matrices, inputs = _prepare_gate_rows(indices, experts, vectors,
                                          ("model-a", "model-b"), layer,
                                          first_row, rows)

    flat = tuple(matrix for group in matrices for matrix in group)
    budget = sum(matrix.block.size for matrix in flat)
    baseline = device.allocated_bytes
    free, _ = device.memory_info()
    headroom = 16 * 1024 * 1024
    if free < budget + headroom:
        raise BufferError("insufficient free VRAM for expert window")
    before_uploads = device.uploads
    tasks = [Task(model, model, tuple(Demand(matrix.block, 1.0)
             for matrix in group)) for model, group in zip(
                 ("model-a", "model-b"), matrices)]
    try:
        with ModelPool(budget, budget, device, workers=4,
                       gpu_headroom_bytes=headroom) as pool:
            with use_tasks(pool, tasks) as session:
                residents = tuple(session.blocks[(matrix.block.model,
                                                  matrix.block.name)] for matrix in flat)
                handles = tuple(resident.device_handle for resident in residents)
                if (any(resident.data is None or handle is None
                        for resident, handle in zip(residents, handles))
                        or len(set(handles)) != len(flat)
                        or device.allocated_bytes != baseline + budget
                        or pool.ledger.used("ram") != budget
                        or pool.ledger.used("gpu") != budget):
                    raise AssertionError("independent RAM/VRAM expert rows required")
                repeated = tuple(inputs[position] for position in range(2)
                                 for _ in range(rows))
                reference = tuple(matrix.matvec(resident, vector)[0]
                                  for matrix, resident, vector in zip(flat, residents,
                                                                       repeated))
                kinds = tuple(matrix.type_code for matrix in flat)
                results = []
                for _ in range(2):
                    actual = device.dots(handles, kinds, repeated)
                    if (len(actual) != len(reference) or
                            any(not isclose(want, got, rel_tol=5e-4, abs_tol=5e-3)
                                for want, got in zip(reference, actual))):
                        raise AssertionError("GPU expert window differs from CPU GGUF")
                    results.append(actual)
                if (device.uploads != before_uploads + len(flat) or
                        device.allocated_bytes != baseline + budget):
                    raise AssertionError("GPU expert rows were reuploaded or freed")
                pool.ledger.check()
        return {"models": 2, "expert_ids": list(experts), "layer": layer,
                "first_row": first_row, "rows_per_model": rows,
                "verified_weight_bytes": budget, "peak_logical_ram_bytes": budget,
                "resident_gpu_weight_bytes": budget, "gpu_uploads": len(flat),
                "dot_calls_on_same_handles": 2,
                "cuda_streams_per_call": len(flat),
                "outputs": [list(results[0][:rows]), list(results[0][rows:])],
                "max_absolute_error": max(abs(want - got) for want, got
                                          in zip(reference, results[0])),
                "full_model_inference": False, "generated_tokens": 0,
                "physical_overlap_measured": False}
    finally:
        if device.allocated_bytes != baseline:
            raise AssertionError("GPU expert row allocations leaked")
