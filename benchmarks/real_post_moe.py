"""Read-only CPU probe of a two-model post-attention MoE residual phase."""

import argparse
import json
from math import fsum, isfinite
from random import Random

from plasma.gguf_index import read_gguf_index
from plasma.qwen35_residual import execute_qwen35_post_moe


def _probe_vector(width: int, seed: int) -> tuple[float, ...]:
    rng = Random(seed)
    return tuple(rng.uniform(-1, 1) for _ in range(width))


def run(file_a: str, file_b: str, *, layer: int = 0,
        top_k: int = 1, epsilon: float = 1e-6) -> dict:
    indices = (read_gguf_index(file_a), read_gguf_index(file_b))
    tensors = ({tensor.name: tensor for tensor in index.tensors}
               for index in indices)
    name = f"blk.{layer}.post_attention_norm.weight"
    widths = []
    for entries in tensors:
        norm = entries.get(name)
        if norm is None or len(norm.dimensions) != 1:
            raise ValueError("missing post-attention norm width")
        widths.append(norm.dimensions[0])
    vectors = tuple(_probe_vector(width, 1729 + number)
                    for number, width in enumerate(widths))
    result = execute_qwen35_post_moe(indices, vectors, layer, top_k, epsilon)
    if any(not isfinite(value) for output in result.outputs for value in output):
        raise AssertionError("nonfinite residual output")
    return {"models": len(indices), "layer": layer, "top_k": top_k,
            "epsilon_supplied_by_caller": epsilon,
            "verified_row_windows": result.windows,
            "verified_weight_bytes": result.verified_bytes,
            "peak_logical_ram_budget_bytes": result.ram_budget_bytes,
            "prefetched_windows": result.prefetched_windows,
            "outputs": [
                {"model": f"model-{number}",
                 "selected_expert_ids": list(result.moe.selected_ids[number - 1]),
                 "routed_nonzero_values": result.moe.routed_nonzero[number - 1],
                 "normalized_nonzero_values": sum(value != 0.0 for value in
                                                  result.normalized_inputs[number - 1]),
                 "residual_output_nonzero_values": sum(value != 0.0 for value in output),
                 "residual_output_l1": round(fsum(abs(value) for value in output), 6)}
                for number, output in enumerate(result.outputs, 1)],
            "post_attention_inputs_are_synthetic": True,
            "independent_real_model_oracle_verified": False,
            "full_model_inference": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file_a")
    parser.add_argument("file_b")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--epsilon", type=float, default=1e-6)
    args = parser.parse_args()
    print(json.dumps(run(args.file_a, args.file_b, layer=args.layer,
                         top_k=args.top_k, epsilon=args.epsilon), indent=2))
