"""Task-priority placement for bounded expert gate rows from several models.

Verified rows share one RAM pool. Each request can change GPU preferences
without invalidating the other models' host copies. This is a partial
matrix operator for caller-supplied vectors, not model inference.
"""

from math import isclose, isfinite

from .gpu_expert_window import _prepare_gate_rows
from .multimodel import ModelPool
from .task_placement import Demand, Task, use_tasks


def execute_task_gate_windows(indices, experts, vectors, device,
                              heat_phases, gpu_weight_budget_bytes, *,
                              layer=0, first_row=0, rows=2):
    """Apply task heat to 2-8 models and compute selected gate output rows.

    A phase pins all rows, evaluates GPU-resident rows on CUDA and the other
    rows on the verified CPU reference. A later phase may change priorities
    after the first request lease ends. At most eight rows run in one batch.
    """
    models = tuple(f"model-{index}" for index in range(len(indices)))
    matrices, inputs = _prepare_gate_rows(indices, experts, vectors, models,
                                          layer, first_row, rows)
    if (type(gpu_weight_budget_bytes) is not int or
            gpu_weight_budget_bytes <= 0 or
            type(heat_phases) not in (tuple, list) or
            not 1 <= len(heat_phases) <= 8):
        raise ValueError("invalid task phases or GPU weight budget")
    for phase in heat_phases:
        if (len(phase) != len(models) or
                any(type(heat) not in (int, float) or not isfinite(heat)
                    or heat < 0 for heat in phase)):
            raise ValueError("one finite nonnegative task heat per model required")

    flat = tuple(matrix for group in matrices for matrix in group)
    ram_budget = sum(matrix.block.size for matrix in flat)
    if gpu_weight_budget_bytes > ram_budget:
        raise ValueError("GPU weight budget exceeds selected rows")
    baseline = device.allocated_bytes
    headroom = 16 * 1024 * 1024
    free, _ = device.memory_info()
    if free < gpu_weight_budget_bytes + headroom:
        raise BufferError("insufficient free VRAM for task-aware expert rows")
    before_uploads = device.uploads
    repeated = tuple(inputs[index] for index in range(len(models))
                     for _ in range(rows))
    phases = []
    try:
        with ModelPool(ram_budget, gpu_weight_budget_bytes, device,
                       workers=min(4, len(flat)),
                       gpu_headroom_bytes=headroom) as pool:
            for phase_number, heats in enumerate(heat_phases):
                tasks = [Task(f"request-{phase_number}-{model}", model,
                              tuple(Demand(matrix.block, heat)
                                    for matrix in group))
                         for model, group, heat in zip(models, matrices, heats)]
                with use_tasks(pool, tasks) as session:
                    residents = tuple(session.blocks[(matrix.block.model,
                                                      matrix.block.name)]
                                      for matrix in flat)
                    if any(resident.data is None for resident in residents):
                        raise AssertionError("verified host expert rows unavailable")
                    positions = tuple(index for index, resident in enumerate(residents)
                                      if resident.device_handle is not None)
                    handles = tuple(residents[index].device_handle for index in positions)
                    if (len(set(handles)) != len(handles) or
                            pool.ledger.used("ram") != ram_budget or
                            pool.ledger.used("gpu") > gpu_weight_budget_bytes or
                            device.allocated_bytes != baseline + pool.ledger.used("gpu")):
                        raise AssertionError("task-aware RAM/VRAM accounting mismatch")
                    reference = tuple(matrix.matvec(resident, vector)[0]
                                      for matrix, resident, vector in zip(
                                          flat, residents, repeated))
                    actual = list(reference)
                    if positions:
                        computed = device.dots(handles,
                                               tuple(flat[index].type_code
                                                     for index in positions),
                                               tuple(repeated[index]
                                                     for index in positions))
                        if len(computed) != len(positions):
                            raise AssertionError("GPU result count differs from selected rows")
                        for index, value in zip(positions, computed):
                            if not isclose(reference[index], value,
                                           rel_tol=5e-4, abs_tol=5e-3):
                                raise AssertionError("priority GPU row differs from CPU GGUF")
                            actual[index] = value
                    phases.append({
                        "task_heat": list(heats),
                        "gpu_rows_per_model": [sum(index in positions
                            for index in range(model_number * rows,
                                               (model_number + 1) * rows))
                            for model_number in range(len(models))],
                        "ram_weight_bytes": pool.ledger.used("ram"),
                        "gpu_weight_bytes": pool.ledger.used("gpu"),
                        "outputs": [actual[index * rows:(index + 1) * rows]
                                    for index in range(len(models))],
                        "max_gpu_absolute_error": max(
                            (abs(reference[index] - actual[index])
                             for index in positions), default=0.0),
                    })
                    pool.ledger.check()
        return {"models": len(models), "rows_per_model": rows,
                "expert_ids": list(experts), "layer": layer,
                "first_row": first_row, "ram_weight_budget_bytes": ram_budget,
                "gpu_weight_budget_bytes": gpu_weight_budget_bytes,
                "gpu_uploads": device.uploads - before_uploads,
                "phases": phases, "full_model_inference": False,
                "generated_tokens": 0, "physical_overlap_measured": False}
    finally:
        if device.allocated_bytes != baseline:
            raise AssertionError("task-aware GPU expert row allocations leaked")
