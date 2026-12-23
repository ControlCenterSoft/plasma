"""Verified, content-addressed compact CPU MoE expert execution.

Selected experts are checked against trusted SHA-256 metadata on cache miss.
Only immutable, previously verified payloads can be reused on cache hit.
"""
from dataclasses import dataclass
from math import isfinite
from .compact_cache import CompactCache
from .cpu_reference import softmax
from .snapshot import verified_snapshot
from .streamed import ExpertSpans


@dataclass(frozen=True)
class TrustedExpert:
    path: str
    sha256: str
    size: int
    spans: ExpertSpans


def _cache_key(expert: TrustedExpert) -> str:
    fields = tuple((s.offset, s.rows, s.cols) for s in
                   (expert.spans.gate, expert.spans.up, expert.spans.down))
    return repr((expert.sha256, expert.size, fields))


def execute(x: list[float], logits: list[float], experts: list[TrustedExpert],
            top_k: int, cache: CompactCache) -> list[float]:
    """Evaluate every selected expert with verified, reusable FP32 buffers."""
    if not x or any(not isfinite(v) for v in x):
        raise ValueError("invalid input")
    if len(experts) != len(logits) or not experts or not 1 <= top_k <= len(experts):
        raise ValueError("invalid routing dimensions")
    probabilities = softmax(logits)
    selected = sorted(range(len(experts)), key=lambda i: (-probabilities[i], i))[:top_k]
    total = sum(probabilities[i] for i in selected)
    output = [0.0] * len(x)
    for index in selected:
        expert = experts[index]
        key = _cache_key(expert)
        value = cache.lookup(key)
        if value is None:
            with verified_snapshot(expert.path, expert.sha256, expert.size) as snapshot:
                value = cache.get(key, snapshot, expert.spans)
        result = value.execute(x)
        if len(result) != len(x):
            raise ValueError("expert output dimension mismatch")
        weight = probabilities[index] / total
        for j, number in enumerate(result):
            output[j] += weight * number
    return output
