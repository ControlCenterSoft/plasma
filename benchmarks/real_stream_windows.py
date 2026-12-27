"""Read-only two-checkpoint probe of bounded task-aware weight windows.

Two distinct rows from each real GGUF are staged over two windows. This
checks byte integrity, tier changes and CPU arithmetic, not LLM inference.
"""

import argparse
import hmac
import json
from hashlib import sha256
from math import isclose
from pathlib import Path

from plasma.cuda_device import CudaDeviceAdapter
from plasma.gguf_index import read_gguf_index
from plasma.gguf_matrix import matrix_rows_from_index
from plasma.multimodel import ModelPool, Resident
from plasma.streaming import ModelSequence, stream_model_windows
from plasma.task_placement import Demand

from .real_gguf_rows import _first_weight


def run(file_a: str, tensor_a: str, file_b: str, tensor_b: str,
        first_row_a: int = 0, first_row_b: int = 0) -> dict:
    paths = (Path(file_a).resolve(), Path(file_b).resolve())
    if paths[0] == paths[1]:
        raise ValueError("stream probe requires two distinct checkpoint files")
    tensors = (tensor_a, tensor_b)
    first_rows = (first_row_a, first_row_b)
    matrices = tuple(tuple(matrix_rows_from_index(index, model, tensor, row + step, 1)
                           for step in range(2))
                     for index, model, tensor, row in zip(
                         (read_gguf_index(path) for path in paths),
                         ("model-a", "model-b"), tensors, first_rows))
    budget = max(matrix.block.size for rows in matrices for matrix in rows)
    sequences = tuple(ModelSequence(model, tuple((Demand(matrix.block,
                            10.0 if model == ("model-a" if step == 0 else "model-b")
                            else 1.0),) for step, matrix in enumerate(rows)))
                      for model, rows in zip(("model-a", "model-b"), matrices))
    transitions = []
    with CudaDeviceAdapter() as device:
        free, _ = device.memory_info()
        if free < budget + 16 * 1024 * 1024:
            raise BufferError("insufficient free VRAM for bounded stream probe")
        with ModelPool(budget, budget, device,
                       gpu_headroom_bytes=16 * 1024 * 1024) as pool:
            with stream_model_windows(pool, sequences) as windows:
                for window in windows:
                    hot = "model-a" if window.index == 0 else "model-b"
                    hot_matrix = matrices[0 if hot == "model-a" else 1][window.index]
                    if window.session.placement.actual_gpu != (
                            (hot, hot_matrix.block.name),):
                        raise AssertionError("hot model did not receive GPU tier")
                    for rows in matrices:
                        matrix = rows[window.index]
                        key = (matrix.block.model, matrix.block.name)
                        resident = window.session.blocks[key]
                        if matrix.block.model == hot:
                            if resident.data is not None or resident.device_handle is None:
                                raise AssertionError("hot row is not GPU only")
                            data = device.download(resident.device_handle)
                        else:
                            if resident.data is None or resident.device_handle is not None:
                                raise AssertionError("cold row is not RAM only")
                            data = resident.data
                        if not hmac.compare_digest(sha256(data).hexdigest(),
                                                   matrix.block.sha256_hex):
                            raise AssertionError("real GGUF row changed during staging")
                        vector = (1.0,) + (0.0,) * (matrix.cols - 1)
                        value = matrix.matvec(Resident(data, resident.device_handle), vector)[0]
                        if not isclose(value, _first_weight(data, matrix.type_code),
                                       rel_tol=1e-6, abs_tol=1e-6):
                            raise AssertionError("real GGUF row differs from coefficient oracle")
                    transitions.append({"window": window.index,
                                        "gpu_model": hot,
                                        "ram_bytes": pool.ledger.used("ram"),
                                        "gpu_bytes": pool.ledger.used("gpu")})
                    pool.ledger.check()
        if device.allocated_bytes:
            raise AssertionError("stream probe leaked a GPU allocation")
    return {"models": 2, "verified_windows": 2, "selected_rows_verified": 4,
            "full_model_inference": False, "transitions": transitions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file_a")
    parser.add_argument("tensor_a")
    parser.add_argument("file_b")
    parser.add_argument("tensor_b")
    parser.add_argument("--first-row-a", type=int, default=0)
    parser.add_argument("--first-row-b", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(run(args.file_a, args.tensor_a, args.file_b, args.tensor_b,
                         args.first_row_a, args.first_row_b), indent=2))
