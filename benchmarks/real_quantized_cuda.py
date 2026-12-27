"""Verify two real GGUF Q8_0/IQ4_XS rows and compute their dots on the GPU.

Run only with the locally compiled original CUDA library. Two different model
files remain leased in a shared RAM budget throughout the probe. No model is
made active and no token is generated.
"""

import argparse
import ctypes
import json
from math import isclose
from os import stat
from pathlib import Path
from random import Random
from struct import pack_into

from plasma.gguf_index import read_gguf_index
from plasma.gguf_matrix import matrix_rows_from_index
from plasma.gpu_quantized import QuantizedDots
from plasma.multimodel import ModelPool
from plasma.task_placement import Demand, Task, use_tasks


def synthetic_basis_checks(gpu: QuantizedDots) -> int:
    """Independent exact one-hot cases for signs and two IQ4 nibble planes."""
    q8 = bytearray(8 * 34)
    pack_into("<e", q8, 0, 2.0)
    q8[2], q8[33] = 3, 255
    pack_into("<e", q8, 7 * 34, 0.5)
    q8[7 * 34 + 33] = 252
    iq4 = bytearray(136)
    pack_into("<eH", iq4, 0, 1.0, 2 | (1 << 14))
    iq4[4], iq4[7] = 1, 14 << 4
    iq4[8] = 8 | (15 << 4)
    iq4[8 + 7 * 16 + 15] = 2
    rows = (bytes(q8), bytes(iq4))
    cases = ((0, 0, (6.0, 1.0)),
             (31, 16, (-2.0, 113.0)),
             (255, 7 * 32 + 15, (-2.0, 166.0)))
    for col_a, col_b, expected in cases:
        vectors = tuple(tuple(float(col == chosen) for col in range(256))
                        for chosen in (col_a, col_b))
        actual = gpu.dots(rows, (8, 23), vectors)
        if any(not isclose(a, b, rel_tol=0.0, abs_tol=1e-5)
               for a, b in zip(actual, expected)):
            raise AssertionError("quantized GPU basis does not match fixture")
    return len(cases) * 2


def run(file_a: str, file_b: str, library: str, *,
        tensor_a: str = "blk.0.ffn_gate_inp.weight",
        tensor_b: str = "token_embd.weight",
        row_a: int = 69, row_b: int = 0) -> dict:
    paths = (Path(file_a).resolve(), Path(file_b).resolve())
    if len({(stat(path).st_dev, stat(path).st_ino) for path in paths}) != 2:
        raise ValueError("two distinct GGUF files required")
    matrices = tuple(matrix_rows_from_index(read_gguf_index(path), model,
                                            tensor, row, 1)
                     for path, model, tensor, row in zip(
                         paths, ("model-a", "model-b"),
                         (tensor_a, tensor_b), (row_a, row_b)))
    if (matrices[0].cols != matrices[1].cols or
            any(matrix.type_code not in (8, 23) for matrix in matrices)):
        raise ValueError("two aligned Q8_0/IQ4_XS rows required")
    gpu = QuantizedDots(library)
    basis_checks = synthetic_basis_checks(gpu)
    budget = sum(matrix.block.size for matrix in matrices)
    tasks = [Task(matrix.block.model, matrix.block.model,
                  (Demand(matrix.block, 1.0),)) for matrix in matrices]
    random = Random(1729)
    vectors = tuple(tuple(ctypes.c_float(random.uniform(-1.0, 1.0)).value
                          for _ in range(matrix.cols)) for matrix in matrices)
    with ModelPool(budget, 0, workers=2) as pool, use_tasks(pool, tasks) as session:
        residents = tuple(session.blocks[(matrix.block.model, matrix.block.name)]
                          for matrix in matrices)
        rows = tuple(resident.data for resident in residents)
        if any(row is None for row in rows):
            raise AssertionError("verified RAM row unavailable")
        if any(all(value == 0.0 for value in matrix.row_values(resident))
               for matrix, resident in zip(matrices, residents)):
            raise ValueError("selected model row is entirely zero")
        reference = tuple(matrix.matvec(resident, vector)[0]
                          for matrix, resident, vector in zip(matrices, residents,
                                                              vectors))
        actual = gpu.dots(rows, tuple(matrix.type_code for matrix in matrices),
                          vectors)
        if any(not isclose(want, got, rel_tol=5e-4, abs_tol=5e-3)
               for want, got in zip(reference, actual)):
            raise AssertionError("quantized GPU dot differs from CPU GGUF reference")
        pool.ledger.check()
    return {"models": 2, "selected_rows_verified": 2,
            "tensors": [tensor_a, tensor_b], "row_ids": [row_a, row_b],
            "gguf_types": [matrix.type_code for matrix in matrices],
            "verified_weight_bytes": budget, "peak_logical_ram_bytes": budget,
            "synthetic_basis_checks": basis_checks,
            "gpu_quantized_row_kernel_verified": True,
            "cuda_streams_submitted_per_call": 2,
            "results": [{"model": model, "cpu": want, "gpu": got,
                         "absolute_error": abs(want - got)}
                        for model, want, got in zip(("model-a", "model-b"),
                                                    reference, actual)],
            "physical_overlap_measured": False, "full_model_inference": False,
            "generated_tokens": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file_a")
    parser.add_argument("file_b")
    parser.add_argument("--library", required=True)
    parser.add_argument("--tensor-a", default="blk.0.ffn_gate_inp.weight")
    parser.add_argument("--tensor-b", default="token_embd.weight")
    parser.add_argument("--row-a", type=int, default=69)
    parser.add_argument("--row-b", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(run(args.file_a, args.file_b, args.library,
                         tensor_a=args.tensor_a, tensor_b=args.tensor_b,
                         row_a=args.row_a, row_b=args.row_b), indent=2))
