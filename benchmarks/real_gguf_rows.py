"""Read-only, bounded probe of two different GGUF checkpoints.

This verifies selected weight rows and optional device round-trips. It does
not decode an LLM token or measure inference throughput.
"""

import argparse
import json
from contextlib import nullcontext
from hashlib import sha256
import hmac
from math import isclose
from pathlib import Path
from struct import unpack_from

from plasma.cuda_device import CudaDeviceAdapter
from plasma.gguf_index import read_gguf_index
from plasma.gguf_matrix import matrix_rows_from_index
from plasma.multimodel import ModelPool, Resident
from plasma.task_placement import Demand, Task, use_tasks, use_tiered_tasks


def _first_weight(data: bytes, kind: int) -> float:
    """Independent single-coefficient oracle for a one-hot input vector."""
    if kind == 0:
        return unpack_from("<f", data)[0]
    if kind == 1:
        return unpack_from("<e", data)[0]
    scale = unpack_from("<e", data)[0]
    if kind == 2:
        return scale * ((data[2] & 15) - 8)
    if kind == 8:
        return scale * unpack_from("<b", data, 2)[0]
    if kind == 23:
        grid = (-127, -104, -83, -65, -49, -35, -22, -10,
                1, 13, 25, 38, 53, 69, 89, 113)
        lower = data[4] & 15
        upper = unpack_from("<H", data, 2)[0] & 3
        return scale * ((upper * 16 + lower) - 32) * grid[data[8] & 15]
    raise ValueError("unsupported probe tensor")


def run(file_a: str, tensor_a: str, file_b: str, tensor_b: str,
        row_a: int = 0, row_b: int = 0, hardware: bool = False) -> dict:
    paths = (Path(file_a).resolve(), Path(file_b).resolve())
    if paths[0] == paths[1]:
        raise ValueError("probe requires two distinct checkpoint files")
    matrices = tuple(matrix_rows_from_index(read_gguf_index(path), model,
                                            tensor, row, 1)
                     for path, model, tensor, row in zip(
                         paths, ("model-a", "model-b"),
                         (tensor_a, tensor_b), (row_a, row_b)))
    total_bytes = sum(matrix.block.size for matrix in matrices)
    context = CudaDeviceAdapter() if hardware else nullcontext(None)
    with context as device:
        if device is not None:
            free, _ = device.memory_info()
            if free < total_bytes + 16 * 1024 * 1024:
                raise BufferError("insufficient free VRAM for bounded real-file probe")
        tasks = [Task(matrix.block.model, matrix.block.model,
                      (Demand(matrix.block, 1.0),)) for matrix in matrices]
        outputs = []
        with ModelPool(total_bytes, total_bytes if hardware else 0, device,
                       gpu_headroom_bytes=16 * 1024 * 1024 if hardware else 0) as pool:
            with use_tasks(pool, tasks) as session:
                for matrix, path, tensor, row in zip(
                        matrices, paths, (tensor_a, tensor_b), (row_a, row_b)):
                    resident = session.blocks[(matrix.block.model, matrix.block.name)]
                    vector = (1.0,) + (0.0,) * (matrix.cols - 1)
                    result = matrix.matvec(resident, vector)[0]
                    expected = _first_weight(resident.data, matrix.type_code)
                    if not isclose(result, expected, rel_tol=1e-6, abs_tol=1e-6):
                        raise AssertionError("selected GGUF row differs from coefficient oracle")
                    if device is not None:
                        if resident.device_handle is None:
                            raise AssertionError("requested GPU residency was not obtained")
                        if device.download(resident.device_handle) != resident.data:
                            raise AssertionError("real-file GPU round-trip mismatch")
                    outputs.append({"model": matrix.block.model,
                                    "file": path.name,
                                    "tensor": tensor, "row": row,
                                    "type_code": matrix.type_code,
                                    "columns": matrix.cols,
                                    "staged_bytes": matrix.block.size,
                                    "one_hot_result": result})
                pool.ledger.check()
        if device is not None and device.allocated_bytes:
            raise AssertionError("device allocation leaked")
    return {"files": 2, "selected_rows_verified": 2,
            "hardware_roundtrip_verified": hardware,
            "full_model_inference": False, "results": outputs}


def run_tier_switch(file_a: str, tensor_a: str, file_b: str, tensor_b: str,
                    row_a: int = 0, row_b: int = 0) -> dict:
    """Keep one row from each real model live, then exchange their tiers.

    The hot row moves to GPU and the cold row stays in RAM. The GPU copy is
    downloaded for verification and CPU arithmetic only; this does not run
    a GPU inference kernel or move an entire model.
    """
    paths = (Path(file_a).resolve(), Path(file_b).resolve())
    if paths[0] == paths[1]:
        raise ValueError("tier switch requires two distinct checkpoint files")
    matrices = tuple(matrix_rows_from_index(read_gguf_index(path), model,
                                            tensor, row, 1)
                     for path, model, tensor, row in zip(
                         paths, ("model-a", "model-b"),
                         (tensor_a, tensor_b), (row_a, row_b)))
    budget = max(matrix.block.size for matrix in matrices)
    report = []
    with CudaDeviceAdapter() as device:
        free, _ = device.memory_info()
        if free < budget + 16 * 1024 * 1024:
            raise BufferError("insufficient free VRAM for tier switch")
        with ModelPool(budget, budget, device,
                       gpu_headroom_bytes=16 * 1024 * 1024) as pool:
            for hot in ("model-a", "model-b"):
                tasks = [Task(matrix.block.model, matrix.block.model,
                              (Demand(matrix.block,
                                      10.0 if matrix.block.model == hot else 1.0),))
                         for matrix in matrices]
                with use_tiered_tasks(pool, tasks) as session:
                    hot_key = next((matrix.block.model, matrix.block.name)
                                   for matrix in matrices if matrix.block.model == hot)
                    if session.placement.actual_gpu != (hot_key,):
                        raise AssertionError("hot model did not obtain GPU placement")
                    for matrix in matrices:
                        key = (matrix.block.model, matrix.block.name)
                        resident = session.blocks[key]
                        if matrix.block.model == hot:
                            if resident.data is not None or resident.device_handle is None:
                                raise AssertionError("hot row is not exclusively on GPU")
                            data = device.download(resident.device_handle)
                        else:
                            if resident.data is None or resident.device_handle is not None:
                                raise AssertionError("cold row is not exclusively in RAM")
                            data = resident.data
                        if not hmac.compare_digest(sha256(data).hexdigest(),
                                                   matrix.block.sha256_hex):
                            raise AssertionError("selected real row changed during tier switch")
                        vector = (1.0,) + (0.0,) * (matrix.cols - 1)
                        value = matrix.matvec(Resident(data, resident.device_handle), vector)[0]
                        if not isclose(value, _first_weight(data, matrix.type_code),
                                       rel_tol=1e-6, abs_tol=1e-6):
                            raise AssertionError("selected row arithmetic differs from oracle")
                    report.append({"gpu_model": hot,
                                   "ram_model": "model-b" if hot == "model-a" else "model-a",
                                   "gpu_bytes": pool.ledger.used("gpu"),
                                   "ram_bytes": pool.ledger.used("ram")})
                    pool.ledger.check()
        if device.allocated_bytes:
            raise AssertionError("tier switch leaked GPU allocation")
    return {"files": 2, "verified_transitions": 2, "full_model_inference": False,
            "transitions": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file_a")
    parser.add_argument("tensor_a")
    parser.add_argument("file_b")
    parser.add_argument("tensor_b")
    parser.add_argument("--row-a", type=int, default=0)
    parser.add_argument("--row-b", type=int, default=0)
    parser.add_argument("--hardware", action="store_true")
    parser.add_argument("--tier-switch", action="store_true",
                        help="verify task-driven RAM/GPU tier changes on real rows")
    args = parser.parse_args()
    if args.tier_switch:
        if not args.hardware:
            parser.error("--tier-switch requires --hardware")
        result = run_tier_switch(args.file_a, args.tensor_a, args.file_b,
                                 args.tensor_b, args.row_a, args.row_b)
    else:
        result = run(args.file_a, args.tensor_a, args.file_b,
                     args.tensor_b, args.row_a, args.row_b, args.hardware)
    print(json.dumps(result, indent=2))
