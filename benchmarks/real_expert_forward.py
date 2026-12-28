"""CPU SwiGLU subgraph for one selected expert from each real GGUF file."""

import argparse
import json
from math import fsum, isfinite
from pathlib import Path

from plasma.gguf_expert import execute_selected_experts
from plasma.gguf_index import read_gguf_index


def run(file_a: str, file_b: str, *, layer: int = 5,
        expert_a: int = 0, expert_b: int = 1) -> dict:
    paths = (Path(file_a).resolve(), Path(file_b).resolve())
    if (paths[0].stat().st_dev, paths[0].stat().st_ino) == (
            paths[1].stat().st_dev, paths[1].stat().st_ino):
        raise ValueError("expert forward probe requires distinct files")
    indices = tuple(read_gguf_index(path) for path in paths)
    if any(index.architecture != "qwen35moe" for index in indices):
        raise ValueError("expert forward probe requires qwen35moe files")
    widths = []
    for index in indices:
        head = next((tensor for tensor in index.tensors
                     if tensor.name == "output_norm.weight"), None)
        if head is None or len(head.dimensions) != 1:
            raise ValueError("missing embedding width")
        widths.append(head.dimensions[0])
    vectors = tuple((1.0,) + (0.0,) * (width - 1) for width in widths)
    result = execute_selected_experts(indices, (expert_a, expert_b), vectors, layer)
    summaries = []
    for number, output in enumerate(result.outputs, 1):
        if any(not isfinite(value) for value in output):
            raise AssertionError("nonfinite expert subgraph output")
        nonzero = sum(value != 0.0 for value in output)
        summaries.append({"model": f"model-{number}", "output_width": len(output),
                          "gate_nonzero": result.gate_nonzero[number - 1],
                          "up_nonzero": result.up_nonzero[number - 1],
                          "hidden_nonzero": result.hidden_nonzero[number - 1],
                          "nonzero_outputs": nonzero,
                          "degenerate_selected_expert": nonzero == 0,
                          "output_l1": round(fsum(abs(value) for value in output), 6)})
    return {"models": 2, "layer": layer, "expert_ids": [expert_a, expert_b],
            "verified_row_windows": result.windows,
            "prefetched_windows": result.prefetched_windows,
            "verified_weight_bytes": result.verified_bytes,
            "logical_ram_budget_bytes": result.ram_budget_bytes,
            "full_expert_subgraphs_executed": 2,
            "nonzero_expert_outputs": sum(item["nonzero_outputs"] > 0
                                          for item in summaries),
            "real_checkpoint_oracle_verified": False,
            "full_model_inference": False, "outputs": summaries}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file_a")
    parser.add_argument("file_b")
    parser.add_argument("--layer", type=int, default=5)
    parser.add_argument("--expert-a", type=int, default=0)
    parser.add_argument("--expert-b", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(run(args.file_a, args.file_b, layer=args.layer,
                         expert_a=args.expert_a, expert_b=args.expert_b), indent=2))
