"""Read-only full tensor inventory and paired-layer size bound for GGUF files."""

import argparse
import json
from pathlib import Path

from plasma.gguf_index import read_gguf_index
from plasma.qwen35_manifest import inspect_qwen35, pair_layer_footprints


def run(paths: tuple[str, ...], ram_bytes: int, gpu_bytes: int) -> dict:
    if (len(paths) < 2 or type(ram_bytes) is not int or type(gpu_bytes) is not int
            or ram_bytes < 0 or gpu_bytes < 0):
        raise ValueError("two model files and nonnegative budgets are required")
    resolved = tuple(Path(path).resolve() for path in paths)
    identities = tuple((path.stat().st_dev, path.stat().st_ino) for path in resolved)
    if len(set(identities)) != len(identities):
        raise ValueError("model files must be distinct")
    manifests = tuple(inspect_qwen35(read_gguf_index(path)) for path in resolved)
    pairs = pair_layer_footprints(manifests)
    full_bytes = sum(item.exact_tensor_bytes for item in manifests)
    largest_pair = max(item.total_bytes for item in pairs)
    models = []
    for number, item in enumerate(manifests, 1):
        models.append({"model": f"model-{number}", "tensor_count": item.tensor_count,
                       "layer_count": len(item.layers),
                       "recurrent_layers": sum(layer.kind == "ssm" for layer in item.layers),
                       "attention_layers": sum(layer.kind == "attention" for layer in item.layers),
                       "expert_count": item.expert_count,
                       "embedding_width": item.embedding_width,
                       "vocabulary_size": item.vocabulary_size,
                       "tensor_types": dict(item.tensor_types),
                       "cpu_row_unsupported_types": item.cpu_row_unsupported_types,
                       "exact_tensor_bytes": item.exact_tensor_bytes})
    return {"metadata_only": True, "full_model_inference": False,
            "model_count": len(models), "models": models,
            "paired_layer_count": len(pairs),
            "largest_paired_layer_bytes": largest_pair,
            "full_weight_bytes": full_bytes,
            "ram_budget_bytes": ram_bytes, "gpu_budget_bytes": gpu_bytes,
            "known_full_residency_shortfall_bytes": max(0, full_bytes - ram_bytes - gpu_bytes),
            "paired_layer_size_lower_bound_over_budget": sum(
                pair.total_bytes > ram_bytes + gpu_bytes for pair in pairs),
            "paired_layer_placement_proven": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", help="two or more distinct GGUF files")
    parser.add_argument("--hardware", action="store_true", help="observe current RAM/VRAM")
    parser.add_argument("--ram-budget-bytes", type=int, default=0)
    parser.add_argument("--gpu-budget-bytes", type=int, default=0)
    args = parser.parse_args()
    if args.hardware:
        from .model_capacity import available_ram_bytes
        from plasma.cuda_device import CudaDeviceAdapter
        with CudaDeviceAdapter() as device:
            gpu, _ = device.memory_info()
        ram = available_ram_bytes()
    else:
        ram, gpu = args.ram_budget_bytes, args.gpu_budget_bytes
    print(json.dumps(run(tuple(args.models), ram, gpu), indent=2))
