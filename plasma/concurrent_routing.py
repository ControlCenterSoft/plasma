"""Concurrent verified CPU MoE routing with pinned compact expert leases.

A correctness-first bridge from verified assets to thread-safe cache leases.
"""
from dataclasses import dataclass
from math import isfinite
from .compact_cache import CompactExpert, load_compact
from .cpu_reference import softmax
from .pinned_cache import PinnedCache
from .snapshot import verified_snapshot
from .streamed import ExpertSpans


@dataclass(frozen=True)
class ExpertAsset:
    path: str
    sha256: str
    size: int
    spans: ExpertSpans


def _identity(asset: ExpertAsset) -> str:
    fields = tuple((s.offset, s.rows, s.cols) for s in
                   (asset.spans.gate, asset.spans.up, asset.spans.down))
    return repr((asset.sha256, asset.size, fields))


def execute(x: list[float], logits: list[float], experts: list[ExpertAsset],
            top_k: int, cache: PinnedCache[CompactExpert]) -> list[float]:
    """Evaluate every selected expert while pinning its verified weight buffer."""
    if not x or any(not isfinite(v) for v in x):
        raise ValueError("invalid input vector")
    if len(experts) != len(logits) or not experts or not 1 <= top_k <= len(experts):
        raise ValueError("invalid routing configuration")
    probabilities = softmax(logits)
    chosen = sorted(range(len(experts)), key=lambda i: (-probabilities[i], i))[:top_k]
    total = sum(probabilities[i] for i in chosen)
    output = [0.0] * len(x)
    for index in chosen:
        asset = experts[index]
        spans = (asset.spans.gate, asset.spans.up, asset.spans.down)
        if any(s.rows <= 0 or s.cols <= 0 for s in spans):
            raise ValueError("invalid matrix dimensions")
        payload_bytes = sum(s.size for s in spans)
        def factory(asset=asset, payload_bytes=payload_bytes):
            with verified_snapshot(asset.path, asset.sha256, asset.size) as path:
                value = load_compact(path, asset.spans)
            if value.nbytes != payload_bytes:
                raise AssertionError("decoded payload size mismatch")
            return value
        with cache.acquire(_identity(asset), payload_bytes, factory) as value:
            result = value.execute(x)
            if len(result) != len(x):
                raise ValueError("expert output mismatch")
            weight = probabilities[index] / total
            for j, number in enumerate(result):
                output[j] += weight * number
    return output
