"""Read-only bounded router-logit probe across two real GGUF checkpoints."""

import argparse
import json
from math import fsum, isfinite
from pathlib import Path
from random import Random

from plasma.gguf_index import read_gguf_index
from plasma.gguf_expert import execute_selected_experts
from plasma.gguf_router import route_expert_candidates
from plasma.qwen35_manifest import inspect_qwen35
from plasma.qwen35_moe import execute_qwen35_moe_subgraph


def run(file_a: str, file_b: str, *, layer: int = 0, top_k: int = 2,
        execute_top_one: bool = False, execute_moe: bool = False) -> dict:
    if execute_top_one and execute_moe:
        raise ValueError("choose one expert diagnostic mode")
    paths = (Path(file_a).resolve(), Path(file_b).resolve())
    if (paths[0].stat().st_dev, paths[0].stat().st_ino) == (
            paths[1].stat().st_dev, paths[1].stat().st_ino):
        raise ValueError("router probe needs distinct model files")
    indices = tuple(read_gguf_index(path) for path in paths)
    manifests = tuple(inspect_qwen35(index) for index in indices)
    widths = {item.embedding_width for item in manifests}
    counts = {item.expert_count for item in manifests}
    if len(widths) != 1 or len(counts) != 1:
        raise ValueError("router probe needs compatible model dimensions")
    rng = Random(1729)
    vector = tuple(rng.uniform(-1.0, 1.0)
                   for _ in range(next(iter(widths))))
    result = route_expert_candidates(indices, (vector, vector), layer, top_k)
    if any(not isfinite(value) for values in result.logits for value in values):
        raise AssertionError("nonfinite router logit")
    report = {"models": 2, "layer": layer, "top_k": top_k,
            "expert_count": next(iter(counts)),
            "verified_row_windows": result.windows,
            "prefetched_windows": result.prefetched_windows,
            "verified_weight_bytes": result.verified_bytes,
            "logical_ram_budget_bytes": result.ram_budget_bytes,
            "selections": [
                {"model": f"model-{number}", "expert_ids": list(ids),
                 "raw_logits": [round(value, 6) for value in selected],
                 "nonzero_logits": sum(value != 0.0 for value in all_values)}
                for number, (ids, selected, all_values) in enumerate(zip(
                    result.selected_ids, result.selected_logits, result.logits), 1)],
            "model_specific_weighting": False,
            "full_model_inference": False}
    if execute_top_one:
        experts = execute_selected_experts(indices, tuple(ids[0] for ids in
            result.selected_ids), (vector, vector), layer)
        report["selected_top_one_diagnostic"] = {
            "expert_ids": [ids[0] for ids in result.selected_ids],
            "verified_row_windows": experts.windows,
            "verified_weight_bytes": experts.verified_bytes,
            "logical_ram_budget_bytes": experts.ram_budget_bytes,
            "nonzero_outputs": [sum(value != 0.0 for value in output)
                                for output in experts.outputs],
            "output_l1": [round(fsum(abs(value) for value in output), 6)
                          for output in experts.outputs],
            "model_specific_weighting": False,
            "full_model_inference": False}
    if execute_moe:
        result = execute_qwen35_moe_subgraph(indices, (vector, vector),
                                             layer, top_k)
        report["bounded_moe_subgraph"] = {
            "expert_ids": [list(ids) for ids in result.selected_ids],
            "routing_weights": [list(weights) for weights in result.routing_weights],
            "shared_gates": list(result.shared_gates),
            "verified_row_windows": result.windows,
            "prefetched_windows": result.prefetched_windows,
            "verified_weight_bytes": result.verified_bytes,
            "peak_logical_ram_budget_bytes": result.ram_budget_bytes,
            "routed_nonzero_values": list(result.routed_nonzero),
            "routed_all_zero": [count == 0 for count in result.routed_nonzero],
            "shared_nonzero_values": list(result.shared_nonzero),
            "nonzero_outputs": [sum(value != 0.0 for value in output)
                                for output in result.outputs],
            "output_l1": [round(fsum(abs(value) for value in output), 6)
                          for output in result.outputs],
            "independent_real_model_oracle_verified": False,
            "full_model_inference": False}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file_a")
    parser.add_argument("file_b")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--execute-top-one", action="store_true",
                        help="diagnostic selected expert CPU subgraph, no MoE weighting")
    parser.add_argument("--execute-moe", action="store_true",
                        help="bounded selected plus shared MoE CPU subgraph")
    args = parser.parse_args()
    print(json.dumps(run(args.file_a, args.file_b, layer=args.layer,
                         top_k=args.top_k,
                         execute_top_one=args.execute_top_one,
                         execute_moe=args.execute_moe), indent=2))
