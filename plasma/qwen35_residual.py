"""Verified two-model CPU reference for the post-attention MoE residual.

The caller supplies vectors after the attention/recurrent residual. This
module evaluates the next RMS normalization, sparse MoE and residual add.
It does not execute the token mixer, a full layer or token generation.
"""

from dataclasses import dataclass
from math import fsum, isfinite, sqrt
from os import stat
from struct import iter_unpack

from .gguf_index import GGUFIndex
from .gguf_matrix import MAX_MATRIX_ELEMENTS
from .multimodel import ModelPool
from .qwen35_moe import MoEBatchResult, execute_qwen35_moe_subgraph
from .task_placement import Demand, Task, use_tasks


@dataclass(frozen=True)
class PostMoEResult:
    normalized_inputs: tuple[tuple[float, ...], ...]
    outputs: tuple[tuple[float, ...], ...]
    moe: MoEBatchResult
    windows: int
    verified_bytes: int
    ram_budget_bytes: int
    prefetched_windows: int


def _rms_norm(values: tuple[float, ...], weights: tuple[float, ...],
              epsilon: float) -> tuple[float, ...]:
    if (not values or len(values) != len(weights) or
            any(not isfinite(value) for value in (*values, *weights))):
        raise ValueError("invalid RMS normalization inputs")
    mean_square = fsum(value * value for value in values) / len(values)
    if not isfinite(mean_square):
        raise ValueError("nonfinite RMS normalization magnitude")
    denominator = sqrt(mean_square + epsilon)
    result = tuple(value / denominator * weight
                   for value, weight in zip(values, weights))
    if any(not isfinite(value) for value in result):
        raise ValueError("nonfinite RMS normalization output")
    return result


def _verified_post_norm(indices: tuple[GGUFIndex, ...],
                        vectors: tuple[tuple[float, ...], ...], layer: int,
                        epsilon: float) -> tuple[tuple[tuple[float, ...], ...], int]:
    name = f"blk.{layer}.post_attention_norm.weight"
    blocks = []
    encodings = []
    for position, (index, vector) in enumerate(zip(indices, vectors)):
        tensor = next((tensor for tensor in index.tensors if tensor.name == name), None)
        if (tensor is None or tensor.dimensions != (len(vector),) or
                tensor.type_code not in (0, 1) or not tensor.exact_payload_size or
                tensor.size != len(vector) * (4 if tensor.type_code == 0 else 2)):
            raise ValueError("unsupported post-attention norm tensor")
        blocks.append(index.block(f"model-{position}", name))
        encodings.append("<f" if tensor.type_code == 0 else "<e")
    tasks = [Task(f"norm-{position}", block.model, (Demand(block, 1.0),))
             for position, block in enumerate(blocks)]
    ram_budget = sum(block.size for block in blocks)
    outputs = []
    with ModelPool(ram_budget, 0, workers=min(4, len(blocks))) as pool:
        with use_tasks(pool, tasks) as session:
            for block, vector, encoding in zip(blocks, vectors, encodings):
                data = session.blocks[(block.model, block.name)].data
                if data is None or len(data) != block.size:
                    raise RuntimeError("verified host norm bytes unavailable")
                weights = tuple(value for value, in iter_unpack(encoding, data))
                outputs.append(_rms_norm(vector, weights, epsilon))
            pool.ledger.check()
        pool.ledger.check()
    return tuple(outputs), ram_budget


def execute_qwen35_post_moe(indices: tuple[GGUFIndex, ...],
                            residuals: tuple[tuple[float, ...], ...],
                            layer: int, top_k: int,
                            epsilon: float) -> PostMoEResult:
    """Normalize verified GGUF weights, run MoE and add each original input.

    The normalization and MoE phases release their own shared pools between
    phases. RAM accounting covers staged weight blocks, not Python vectors.
    Epsilon is explicit because model configuration must supply its value.
    """
    if (len(indices) < 2 or len(indices) != len(residuals) or
            type(layer) is not int or layer < 0 or
            type(top_k) is not int or top_k < 1 or
            type(epsilon) not in (int, float) or not isfinite(epsilon) or
            not 0 < epsilon <= 1 or
            any(index.architecture != "qwen35moe" for index in indices) or
            any(not 1 <= len(vector) <= MAX_MATRIX_ELEMENTS or
                any(not isfinite(value) for value in vector)
                for vector in residuals) or
            len({(info.st_dev, info.st_ino) for info in
                 (stat(index.path) for index in indices)}) != len(indices)):
        raise ValueError("invalid two-model post-MoE request")
    normalized, norm_bytes = _verified_post_norm(indices, residuals, layer, epsilon)
    moe = execute_qwen35_moe_subgraph(indices, normalized, layer, top_k)
    outputs = tuple(tuple(before + change for before, change in zip(original, update))
                    for original, update in zip(residuals, moe.outputs))
    if any(not isfinite(value) for vector in outputs for value in vector):
        raise ValueError("nonfinite post-MoE residual output")
    return PostMoEResult(normalized, outputs, moe, moe.windows + 1,
                         moe.verified_bytes + norm_bytes,
                         max(norm_bytes, moe.ram_budget_bytes),
                         moe.prefetched_windows)
