"""Read-only capacity lower bound for several indexed GGUF checkpoints.

This module inspects tensor directories, not tensor contents. It does not
reserve memory, choose a feasible placement, or claim that a model can run.
"""

from pathlib import Path

from .gguf_index import read_gguf_index


def model_capacity(paths: tuple[str | Path, ...], ram_available_bytes: int,
                   gpu_available_bytes: int, ram_reserve_bytes: int = 0,
                   gpu_reserve_bytes: int = 0) -> dict:
    """Report a necessary condition for simultaneous weight residency.

    Exact tensor payloads form a trustworthy lower bound. Opaque spans can
    include alignment padding, so they are reported separately and never used
    to declare an impossible placement. A zero lower-bound deficit is not
    evidence of feasibility: allocation granularity, KV cache, runtime state
    and concurrently running programs still need separate checks.
    """
    budgets = (ram_available_bytes, gpu_available_bytes,
               ram_reserve_bytes, gpu_reserve_bytes)
    if any(type(value) is not int or value < 0 for value in budgets):
        raise ValueError("memory budgets and reserves must be nonnegative integers")
    if len(paths) < 2:
        raise ValueError("at least two model files are required")
    files = tuple(Path(path).resolve() for path in paths)
    identities = tuple((path.stat().st_dev, path.stat().st_ino) for path in files)
    if len(set(identities)) != len(identities):
        raise ValueError("model files must be distinct")
    models = []
    for number, path in enumerate(files, 1):
        index = read_gguf_index(path)
        if not index.tensors:
            raise ValueError("GGUF model has no tensor weights")
        exact = sum(tensor.size for tensor in index.tensors
                    if tensor.exact_payload_size)
        opaque = sum(tensor.size for tensor in index.tensors
                     if not tensor.exact_payload_size)
        models.append({"model": f"model-{number}", "architecture": index.architecture,
                       "tensor_count": len(index.tensors),
                       "exact_tensor_bytes": exact, "opaque_span_bytes": opaque,
                       "opaque_tensor_count": sum(not tensor.exact_payload_size
                                                  for tensor in index.tensors),
                       "largest_tensor_span_bytes": max(tensor.size
                                                        for tensor in index.tensors)})
    ram = max(0, ram_available_bytes - ram_reserve_bytes)
    gpu = max(0, gpu_available_bytes - gpu_reserve_bytes)
    exact_total = sum(model["exact_tensor_bytes"] for model in models)
    opaque_total = sum(model["opaque_span_bytes"] for model in models)
    return {"models": models, "model_count": len(models),
            "ram_usable_bytes": ram, "gpu_usable_bytes": gpu,
            "exact_tensor_bytes": exact_total,
            "opaque_span_bytes": opaque_total,
            "known_shortfall_bytes": max(0, exact_total - ram - gpu),
            "span_shortfall_upper_bound_bytes": max(
                0, exact_total + opaque_total - ram - gpu),
            "full_residency_impossible_from_exact_bytes": exact_total > ram + gpu,
            "full_residency_proven": False}
