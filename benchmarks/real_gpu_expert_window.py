"""Read-only two-model CUDA probe for a bounded selected expert gate window."""

import argparse
import ctypes
import json
from random import Random

from plasma.gguf_index import read_gguf_index
from plasma.gpu_expert_window import execute_gate_window
from plasma.resident_gpu import ResidentQuantizedDevice


def run(file_a: str, file_b: str, library: str, *, expert_a=69,
        expert_b=120, layer=0, first_row=0, rows=4) -> dict:
    indices = (read_gguf_index(file_a), read_gguf_index(file_b))
    tensor_name = f"blk.{layer}.ffn_gate_exps.weight"
    width = next(tensor.dimensions[0] for tensor in indices[0].tensors
                 if tensor.name == tensor_name)
    vectors = tuple(tuple(ctypes.c_float(random.uniform(-1, 1)).value
                          for _ in range(width))
                    for random in (Random(1729), Random(1730)))
    with ResidentQuantizedDevice(library) as device:
        return execute_gate_window(indices, (expert_a, expert_b), vectors,
                                   device, layer=layer, first_row=first_row,
                                   rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file_a")
    parser.add_argument("file_b")
    parser.add_argument("--library", required=True)
    parser.add_argument("--expert-a", type=int, default=69)
    parser.add_argument("--expert-b", type=int, default=120)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--first-row", type=int, default=0)
    parser.add_argument("--rows", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run(args.file_a, args.file_b, args.library,
                         expert_a=args.expert_a, expert_b=args.expert_b,
                         layer=args.layer, first_row=args.first_row,
                         rows=args.rows), indent=2))
