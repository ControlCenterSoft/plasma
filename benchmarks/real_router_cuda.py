"""Two verified real GGUF router rows, CPU decode and parallel CUDA F32 dots.

Compile the original CUDA source locally with nvcc before running. The weight
rows are verified and leased together. This does not run a quantized GPU layer,
perform task-aware placement of complete models or generate tokens.
"""

import argparse
import ctypes
import json
from math import fsum, isclose
from os import stat
from pathlib import Path
from random import Random

from plasma.gguf_index import read_gguf_index
from plasma.gguf_matrix import matrix_rows_from_index
from plasma.gpu_f32 import F32Dots
from plasma.multimodel import ModelPool
from plasma.task_placement import Demand, Task, use_tasks


def run(file_a: str, file_b: str, library: str, *, row_a: int = 69,
        row_b: int = 102, layer: int = 0) -> dict:
    paths = (Path(file_a).resolve(), Path(file_b).resolve())
    if len({(stat(path).st_dev, stat(path).st_ino) for path in paths}) != 2:
        raise ValueError("two distinct GGUF files required")
    name = f"blk.{layer}.ffn_gate_inp.weight"
    matrices = tuple(matrix_rows_from_index(read_gguf_index(path), model,
                                            name, row, 1)
                     for path, model, row in zip(paths, ("model-a", "model-b"),
                                                 (row_a, row_b)))
    if matrices[0].cols != matrices[1].cols or matrices[0].cols > 4096:
        raise ValueError("probe requires equal bounded router widths")
    budget = sum(matrix.block.size for matrix in matrices)
    tasks = [Task(matrix.block.model, matrix.block.model,
                  (Demand(matrix.block, 1.0),)) for matrix in matrices]
    random = Random(1729)
    vectors = tuple(tuple(ctypes.c_float(random.uniform(-1.0, 1.0)).value
                          for _ in range(matrix.cols)) for matrix in matrices)
    with ModelPool(budget, 0, workers=2) as pool, use_tasks(pool, tasks) as session:
        rows = tuple(matrix.row_values(session.blocks[(matrix.block.model,
                                                     matrix.block.name)])
                     for matrix in matrices)
        if any(all(value == 0.0 for value in row) for row in rows):
            raise ValueError("selected router row is entirely zero")
        # Match the F32 transfers into CUDA; separately validate the GPU
        # reduction against a high-precision sum on those same values.
        rows_f32 = tuple(tuple(ctypes.c_float(value).value for value in row)
                         for row in rows)
        reference = tuple(fsum(weight * value for weight, value in zip(row, vector))
                          for row, vector in zip(rows_f32, vectors))
        actual = F32Dots(library).dots(rows_f32, vectors)
        if any(not isclose(want, got, rel_tol=5e-4, abs_tol=5e-3)
               for want, got in zip(reference, actual)):
            raise AssertionError("GPU F32 dot differs from independent CPU sum")
        pool.ledger.check()
    return {"models": 2, "selected_rows_verified": 2,
            "router_tensor": name, "rows": [row_a, row_b],
            "verified_weight_bytes": budget, "peak_logical_ram_bytes": budget,
            "gpu_f32_kernel_verified": True, "cuda_streams_submitted": 2,
            "results": [{"model": model, "cpu": want, "gpu": got,
                         "absolute_error": abs(want - got)}
                        for model, want, got in zip(("model-a", "model-b"),
                                                    reference, actual)],
            "physical_overlap_measured": False, "quantized_gpu_inference": False,
            "full_model_inference": False, "generated_tokens": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file_a")
    parser.add_argument("file_b")
    parser.add_argument("--library", required=True)
    parser.add_argument("--row-a", type=int, default=69)
    parser.add_argument("--row-b", type=int, default=102)
    parser.add_argument("--layer", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(run(args.file_a, args.file_b, args.library,
                         row_a=args.row_a, row_b=args.row_b,
                         layer=args.layer), indent=2))
