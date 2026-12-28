"""Two verified model rows remain GPU-resident across two CUDA dot calls.

This read-only probe uses the same shared placement ledger as the model pool.
It does not retain a whole model, execute a full embedding or generate tokens.
"""

import argparse
import ctypes
import json
from math import isclose
from os import stat
from pathlib import Path
from random import Random

from plasma.gguf_index import read_gguf_index
from plasma.gguf_matrix import matrix_rows_from_index
from plasma.multimodel import ModelPool
from plasma.resident_gpu import ResidentQuantizedDevice
from plasma.task_placement import Demand, Task, use_tasks


def _vector(width: int, seed: int) -> tuple[float, ...]:
    random = Random(seed)
    return tuple(ctypes.c_float(random.uniform(-1, 1)).value
                 for _ in range(width))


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
    budget = sum(matrix.block.size for matrix in matrices)
    tasks = [Task(matrix.block.model, matrix.block.model,
                  (Demand(matrix.block, 1.0),)) for matrix in matrices]
    outputs = []
    with ResidentQuantizedDevice(library) as device:
        free, _ = device.memory_info()
        if free < budget + 16 * 1024 * 1024:
            raise BufferError("insufficient free VRAM for resident row probe")
        with ModelPool(budget, budget, device, workers=2,
                       gpu_headroom_bytes=16 * 1024 * 1024) as pool:
            with use_tasks(pool, tasks) as session:
                residents = tuple(session.blocks[(matrix.block.model,
                                                 matrix.block.name)]
                                  for matrix in matrices)
                if any(resident.data is None or resident.device_handle is None
                       for resident in residents):
                    raise AssertionError("both verified rows must stay in RAM and GPU")
                handles = tuple(resident.device_handle for resident in residents)
                if len(set(handles)) != 2 or device.allocated_bytes != budget:
                    raise AssertionError("two independent GPU allocations required")
                if (pool.ledger.used("ram") != budget or
                        pool.ledger.used("gpu") != budget):
                    raise AssertionError("RAM/VRAM ledger differs from selected rows")
                for seed in (1729, 1730):
                    vectors = tuple(_vector(matrix.cols, seed + position)
                        for position, matrix in enumerate(matrices))
                    reference = tuple(matrix.matvec(resident, vector)[0]
                                      for matrix, resident, vector in zip(
                                          matrices, residents, vectors))
                    actual = device.dots(handles, tuple(matrix.type_code
                                                        for matrix in matrices),
                                         vectors)
                    if any(not isclose(want, got, rel_tol=5e-4, abs_tol=5e-3)
                           for want, got in zip(reference, actual)):
                        raise AssertionError("resident GPU dot differs from CPU GGUF")
                    outputs.append([{"model": model, "cpu": want,
                                     "gpu": got, "absolute_error": abs(want - got)}
                                    for model, want, got in zip(
                                        ("model-a", "model-b"), reference, actual)])
                if device.uploads != 2 or device.allocated_bytes != budget:
                    raise AssertionError("row handle re-uploaded or freed during calls")
                pool.ledger.check()
        if device.allocated_bytes:
            raise AssertionError("GPU rows leaked after pool close")
    return {"models": 2, "verified_weight_bytes": budget,
            "peak_logical_ram_bytes": budget, "resident_gpu_weight_bytes": budget,
            "gpu_uploads": 2, "dot_calls_on_same_handles": 2,
            "cuda_streams_per_call": 2, "results": outputs,
            "full_model_inference": False, "generated_tokens": 0,
            "physical_overlap_measured": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file_a")
    parser.add_argument("file_b")
    parser.add_argument("--library", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.file_a, args.file_b, args.library), indent=2))
