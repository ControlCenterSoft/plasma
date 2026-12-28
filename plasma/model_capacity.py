"""Read-only capacity lower bound for several indexed GGUF checkpoints.

This module inspects tensor directories, not tensor contents. It does not
reserve memory, choose a feasible placement, or claim that a model can run.
"""

from pathlib import Path
import re

from .gguf_index import read_gguf_index


_SHARD_NAME = re.compile(r"(.+)-([0-9]{5})-of-([0-9]{5})\.gguf\Z")


def _paths(spec: str | Path | tuple[str | Path, ...]) -> tuple[Path, ...]:
    if isinstance(spec, (str, Path)):
        return (Path(spec).resolve(),)
    if (not isinstance(spec, tuple) or not spec or
            any(not isinstance(item, (str, Path)) for item in spec)):
        raise ValueError("a model needs a file or ordered shard tuple")
    return tuple(Path(item).resolve() for item in spec)


def _indexes(group: tuple[Path, ...]):
    indexes = tuple(read_gguf_index(path) for path in group)
    first = indexes[0]
    if first.split is None:
        if len(indexes) != 1:
            raise ValueError("unsharded GGUF must be one file")
        return indexes
    split = first.split
    if len(indexes) != split.count:
        raise ValueError("split GGUF requires complete ordered shard group")
    match = _SHARD_NAME.fullmatch(group[0].name)
    if (match is None or int(match[2]) != 1 or int(match[3]) != split.count or
            not first.architecture):
        raise ValueError("invalid first GGUF shard")
    family = (group[0].parent, match[1])
    seen: set[str] = set()
    for number, (path, index) in enumerate(zip(group, indexes)):
        item = _SHARD_NAME.fullmatch(path.name)
        if (item is None or (path.parent, item[1]) != family or
                int(item[2]) != number + 1 or int(item[3]) != split.count or
                index.split is None or index.split.number != number or
                index.split.count != split.count or
                index.split.tensor_count != split.tensor_count or
                (index.architecture and index.architecture != first.architecture)):
            raise ValueError("incompatible GGUF shard group")
        names = {tensor.name for tensor in index.tensors}
        if names & seen:
            raise ValueError("duplicate GGUF tensor across shards")
        seen.update(names)
    if len(seen) != split.tensor_count:
        raise ValueError("GGUF shard tensor count mismatch")
    return indexes


def model_capacity(paths: tuple[str | Path | tuple[str | Path, ...], ...],
                   ram_available_bytes: int,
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
        raise ValueError("at least two model groups are required")
    groups = tuple(_paths(spec) for spec in paths)
    files = tuple(path for group in groups for path in group)
    identities = tuple((path.stat().st_dev, path.stat().st_ino) for path in files)
    if len(set(identities)) != len(identities):
        raise ValueError("model files must be distinct")
    models = []
    for number, group in enumerate(groups, 1):
        indexes = _indexes(group)
        tensors = tuple(tensor for index in indexes for tensor in index.tensors)
        if not tensors:
            raise ValueError("GGUF model has no tensor weights")
        exact = sum(tensor.size for tensor in tensors
                    if tensor.exact_payload_size)
        opaque = sum(tensor.size for tensor in tensors
                     if not tensor.exact_payload_size)
        models.append({"model": f"model-{number}",
                       "architecture": indexes[0].architecture,
                       "shard_count": len(indexes), "tensor_count": len(tensors),
                       "exact_tensor_bytes": exact, "opaque_span_bytes": opaque,
                       "opaque_tensor_count": sum(not tensor.exact_payload_size
                                                  for tensor in tensors),
                       "largest_tensor_span_bytes": max(tensor.size
                                                        for tensor in tensors)})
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
