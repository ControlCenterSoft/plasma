"""Plasma CPU reference for on-demand routed file-backed experts.

Each selected expert is loaded, evaluated and released before the next one.
This is a numerical reference, not a GPU execution backend.
"""
from dataclasses import dataclass
from math import isfinite
from .cpu_reference import softmax
from .streamed import ExpertSpans, execute_expert


@dataclass(frozen=True)
class FileExpert:
    path: str
    spans: ExpertSpans


def routed_file_experts(x: list[float], logits: list[float],
                        experts: list[FileExpert], top_k: int,
                        max_inflight_bytes: int = 8 * 1024 * 1024) -> list[float]:
    """Evaluate every selected expert in sequence, with normalized top-k weights."""
    if not x or any(not isfinite(v) for v in x):
        raise ValueError("invalid input")
    if len(experts) != len(logits) or not experts or not 1 <= top_k <= len(experts):
        raise ValueError("invalid routing configuration")
    if max_inflight_bytes <= 0:
        raise ValueError("invalid transfer budget")
    probabilities = softmax(logits)
    selected = sorted(range(len(experts)), key=lambda i: (-probabilities[i], i))[:top_k]
    normalizer = sum(probabilities[i] for i in selected)
    output = [0.0] * len(x)
    for index in selected:
        expert = experts[index]
        values = execute_expert(expert.path, expert.spans, x, max_inflight_bytes)
        if len(values) != len(x):
            raise ValueError("invalid expert output shape")
        scale = probabilities[index] / normalizer
        for j, value in enumerate(values):
            output[j] += scale * value
    return output
