"""Verified file-backed CPU MoE execution with bounded snapshot lifetime."""
from dataclasses import dataclass
from math import isfinite
from .cpu_reference import softmax
from .snapshot import verified_snapshot
from .streamed import ExpertSpans, execute_expert


@dataclass(frozen=True)
class VerifiedExpert:
    path: str
    sha256: str
    size: int
    spans: ExpertSpans


def execute_verified(x: list[float], logits: list[float],
                     experts: list[VerifiedExpert], top_k: int,
                     max_inflight_bytes: int = 8 * 1024 * 1024) -> list[float]:
    """Only selected, digest-verified expert snapshots are ever evaluated.

    This reference intentionally reloads each selected expert. It does not
    reuse a mutable-path cache, and each snapshot is cleaned up on exit.
    """
    if not x or any(not isfinite(v) for v in x):
        raise ValueError("invalid input")
    if len(logits) != len(experts) or not experts or not 1 <= top_k <= len(experts):
        raise ValueError("invalid routing configuration")
    if max_inflight_bytes <= 0:
        raise ValueError("invalid read budget")
    probabilities = softmax(logits)
    selected = sorted(range(len(experts)), key=lambda i: (-probabilities[i], i))[:top_k]
    denominator = sum(probabilities[i] for i in selected)
    result = [0.0] * len(x)
    for index in selected:
        expert = experts[index]
        with verified_snapshot(expert.path, expert.sha256, expert.size) as path:
            values = execute_expert(path, expert.spans, x, max_inflight_bytes)
        if len(values) != len(x):
            raise ValueError("expert output shape mismatch")
        weight = probabilities[index] / denominator
        for j, value in enumerate(values):
            result[j] += weight * value
    return result
