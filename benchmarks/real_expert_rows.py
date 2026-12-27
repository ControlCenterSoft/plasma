"""Bounded two-checkpoint expert-row tier switch; no full expert execution."""

import argparse
import hmac
import json
from hashlib import sha256
from math import isclose
from pathlib import Path

from plasma.cuda_device import CudaDeviceAdapter
from plasma.gguf_index import read_gguf_index
from plasma.gguf_matrix import matrix_expert_rows_from_index
from plasma.multimodel import ModelPool, Resident
from plasma.task_placement import Demand, Task, use_tiered_tasks

from .real_gguf_rows import _first_weight


def run(file_a: str, file_b: str, *, layer: int = 0,
        expert_a: int = 0, expert_b: int = 1,
        row_a: int = 0, row_b: int = 0) -> dict:
    paths = (Path(file_a).resolve(), Path(file_b).resolve())
    if (paths[0].stat().st_dev, paths[0].stat().st_ino) == (
            paths[1].stat().st_dev, paths[1].stat().st_ino):
        raise ValueError("expert probe requires distinct checkpoints")
    if type(layer) is not int or layer < 0:
        raise ValueError("invalid expert layer")
    name = f"blk.{layer}.ffn_gate_exps.weight"
    matrices = tuple(matrix_expert_rows_from_index(
        read_gguf_index(path), model, name, expert, row, 1)
        for path, model, expert, row in zip(
            paths, ("model-a", "model-b"), (expert_a, expert_b), (row_a, row_b)))
    budget = max(matrix.block.size for matrix in matrices)
    transitions = []
    with CudaDeviceAdapter() as device:
        free, _ = device.memory_info()
        if free < budget + 16 * 1024 * 1024:
            raise BufferError("insufficient free VRAM for expert row probe")
        with ModelPool(budget, budget, device,
                       gpu_headroom_bytes=16 * 1024 * 1024) as pool:
            for hot in ("model-a", "model-b"):
                tasks = [Task(matrix.block.model, matrix.block.model,
                              (Demand(matrix.block,
                                      10.0 if matrix.block.model == hot else 1.0),))
                         for matrix in matrices]
                with use_tiered_tasks(pool, tasks) as session:
                    if session.placement.actual_gpu != ((hot, next(
                            matrix.block.name for matrix in matrices
                            if matrix.block.model == hot)),):
                        raise AssertionError("hot expert row did not reach GPU")
                    for matrix in matrices:
                        resident = session.blocks[(matrix.block.model, matrix.block.name)]
                        if matrix.block.model == hot:
                            if resident.data is not None or resident.device_handle is None:
                                raise AssertionError("hot expert row is not GPU only")
                            data = device.download(resident.device_handle)
                        else:
                            if resident.data is None or resident.device_handle is not None:
                                raise AssertionError("cold expert row is not RAM only")
                            data = resident.data
                        if not hmac.compare_digest(sha256(data).hexdigest(),
                                                   matrix.block.sha256_hex):
                            raise AssertionError("expert row integrity mismatch")
                        value = matrix.matvec(Resident(data, resident.device_handle),
                                              (1.0,) + (0.0,) * (matrix.cols - 1))[0]
                        if not isclose(value, _first_weight(data, matrix.type_code),
                                       rel_tol=1e-6, abs_tol=1e-6):
                            raise AssertionError("expert coefficient mismatch")
                    transitions.append({"hot_model": hot,
                                        "ram_bytes": pool.ledger.used("ram"),
                                        "gpu_bytes": pool.ledger.used("gpu")})
                    pool.ledger.check()
        if device.allocated_bytes:
            raise AssertionError("expert row GPU allocation leaked")
    return {"models": 2, "expert_ids": [expert_a, expert_b],
            "selected_rows_verified": 2, "placement_transitions_verified": 2,
            "selected_bytes": sum(matrix.block.size for matrix in matrices),
            "ram_budget_bytes": budget, "gpu_budget_bytes": budget,
            "full_expert_execution": False, "full_model_inference": False,
            "transitions": transitions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file_a")
    parser.add_argument("file_b")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert-a", type=int, default=0)
    parser.add_argument("--expert-b", type=int, default=1)
    parser.add_argument("--row-a", type=int, default=0)
    parser.add_argument("--row-b", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(run(args.file_a, args.file_b, layer=args.layer,
                         expert_a=args.expert_a, expert_b=args.expert_b,
                         row_a=args.row_a, row_b=args.row_b), indent=2))
