"""Task-priority switch between two real RAM/GPU model row placements.

Both verified rows stay in RAM. Only the hot model has one GPU-resident row;
its selected dot runs on CUDA while the cold model remains CPU-readable.
Priority reverses after the first request lease ends. No full model runs.
"""

import argparse
import ctypes
import json
from math import isclose, isfinite
from os import stat
from pathlib import Path
from random import Random

from plasma.gguf_index import read_gguf_index
from plasma.gguf_matrix import matrix_rows_from_index
from plasma.multimodel import ModelPool
from plasma.resident_gpu import ResidentQuantizedDevice
from plasma.task_placement import Demand, Task, use_tasks


def run(file_a: str, file_b: str, library: str) -> dict:
    paths = (Path(file_a).resolve(), Path(file_b).resolve())
    if len({(stat(path).st_dev, stat(path).st_ino) for path in paths}) != 2:
        raise ValueError("two distinct model files required")
    matrices = tuple(matrix_rows_from_index(read_gguf_index(path), model,
                                            "token_embd.weight", 0, 1)
                     for path, model in zip(paths, ("model-a", "model-b")))
    if (matrices[0].cols != matrices[1].cols or
            any(matrix.type_code not in (8, 23) for matrix in matrices)):
        raise ValueError("aligned Q8_0/IQ4_XS embedding rows required")
    by_model = {matrix.block.model: matrix for matrix in matrices}
    ram_budget = sum(matrix.block.size for matrix in matrices)
    gpu_budget = max(matrix.block.size for matrix in matrices)
    report = []
    with ResidentQuantizedDevice(library) as device:
        free, _ = device.memory_info()
        if free < gpu_budget + 16 * 1024 * 1024:
            raise BufferError("insufficient free VRAM for task switch")
        with ModelPool(ram_budget, gpu_budget, device, workers=2,
                       gpu_headroom_bytes=16 * 1024 * 1024) as pool:
            for step, hot in enumerate(("model-a", "model-b")):
                cold = "model-b" if hot == "model-a" else "model-a"
                tasks = [Task(matrix.block.model, matrix.block.model,
                              (Demand(matrix.block, 10.0 if
                                      matrix.block.model == hot else 1.0),))
                         for matrix in matrices]
                with use_tasks(pool, tasks) as session:
                    hot_matrix, cold_matrix = by_model[hot], by_model[cold]
                    hot_row = session.blocks[(hot, hot_matrix.block.name)]
                    cold_row = session.blocks[(cold, cold_matrix.block.name)]
                    if session.placement.actual_gpu != ((hot, hot_matrix.block.name),):
                        raise AssertionError("task priority did not select hot GPU row")
                    if (hot_row.data is None or hot_row.device_handle is None or
                            cold_row.data is None or cold_row.device_handle is not None):
                        raise AssertionError("wrong RAM/GPU row residency")
                    rng = Random(1729 + step)
                    vector = tuple(ctypes.c_float(rng.uniform(-1, 1)).value
                                   for _ in range(hot_matrix.cols))
                    cpu = hot_matrix.matvec(hot_row, vector)[0]
                    gpu = device.dots((hot_row.device_handle,),
                                      (hot_matrix.type_code,), (vector,))[0]
                    if not isclose(cpu, gpu, rel_tol=5e-4, abs_tol=5e-3):
                        raise AssertionError("hot GPU row differs from CPU GGUF")
                    cold_vector = (1.0,) + (0.0,) * (cold_matrix.cols - 1)
                    cold_cpu = cold_matrix.matvec(cold_row, cold_vector)[0]
                    if not isfinite(cold_cpu):
                        raise AssertionError("cold RAM row is nonfinite")
                    if (pool.ledger.used("ram") != ram_budget or
                            pool.ledger.used("gpu") != hot_matrix.block.size or
                            device.allocated_bytes != hot_matrix.block.size):
                        raise AssertionError("task switch exceeds row budget")
                    report.append({"hot_gpu_model": hot, "cold_ram_model": cold,
                                   "gpu_weight_bytes": hot_matrix.block.size,
                                   "ram_weight_bytes": ram_budget,
                                   "hot_cpu": cpu, "hot_gpu": gpu,
                                   "absolute_error": abs(cpu - gpu),
                                   "cold_cpu_basis": cold_cpu})
                    pool.ledger.check()
            if device.uploads != 2:
                raise AssertionError("each hot row should upload exactly once")
        if device.allocated_bytes:
            raise AssertionError("device rows leaked after task switch")
    return {"models": 2, "verified_transitions": 2,
            "shared_ram_weight_budget_bytes": ram_budget,
            "gpu_weight_budget_bytes": gpu_budget, "gpu_uploads": 2,
            "transitions": report, "full_model_inference": False,
            "generated_tokens": 0, "physical_overlap_measured": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file_a")
    parser.add_argument("file_b")
    parser.add_argument("--library", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.file_a, args.file_b, args.library), indent=2))
