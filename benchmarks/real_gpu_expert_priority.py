"""Read-only task-priority switch across real two-model expert gate windows."""

import argparse
import ctypes
import json
from random import Random

from plasma.gguf_index import read_gguf_index
from plasma.gguf_matrix import matrix_expert_rows_from_index
from plasma.gpu_expert_priority import execute_task_gate_windows
from plasma.resident_gpu import ResidentQuantizedDevice


def run(file_a: str, file_b: str, library: str, *, expert_a=69,
        expert_b=120, layer=0, first_row=41, rows=4) -> dict:
    indices = (read_gguf_index(file_a), read_gguf_index(file_b))
    tensor = f"blk.{layer}.ffn_gate_exps.weight"
    width = next(item.dimensions[0] for item in indices[0].tensors
                 if item.name == tensor)
    vectors = tuple(tuple(ctypes.c_float(random.uniform(-1, 1)).value
                          for _ in range(width))
                    for random in (Random(1729), Random(1730)))
    first_a = matrix_expert_rows_from_index(indices[0], "model-a", tensor,
                                            expert_a, first_row, 1)
    first_b = matrix_expert_rows_from_index(indices[1], "model-b", tensor,
                                            expert_b, first_row, 1)
    if (rows != 4 or first_a.type_code != 8 or first_b.type_code != 23
            or first_a.block.size != 2 * first_b.block.size):
        raise ValueError("four Q8_0/IQ4_XS rows required for this switch probe")
    budget = 3 * first_a.block.size + first_b.block.size
    with ResidentQuantizedDevice(library) as device:
        report = execute_task_gate_windows(
            indices, (expert_a, expert_b), vectors, device,
            ((10.0, 1.0), (1.0, 10.0)), budget,
            layer=layer, first_row=first_row, rows=rows)
        placement = [phase["gpu_rows_per_model"] for phase in report["phases"]]
        if placement != [[3, 1], [1, 4]]:
            raise AssertionError("task heat did not rebalance GPU expert rows")
        if any(not any(value != 0 for value in model)
               for phase in report["phases"] for model in phase["outputs"]):
            raise AssertionError("selected real expert window was all zero")
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file_a")
    parser.add_argument("file_b")
    parser.add_argument("--library", required=True)
    parser.add_argument("--expert-a", type=int, default=69)
    parser.add_argument("--expert-b", type=int, default=120)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--first-row", type=int, default=41)
    parser.add_argument("--rows", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run(args.file_a, args.file_b, args.library,
                         expert_a=args.expert_a, expert_b=args.expert_b,
                         layer=args.layer, first_row=args.first_row,
                         rows=args.rows), indent=2))
