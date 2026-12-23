"""Independent CPU reference for causal scaled dot-product attention.

Reference-only Python implementation, with explicit KV-cache state.
"""
from dataclasses import dataclass, field
from math import sqrt, isfinite
from .cpu_reference import softmax


def dot(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a or any(not isfinite(x) for x in a + b):
        raise ValueError("invalid vector dimensions or values")
    return sum(x * y for x, y in zip(a, b))


@dataclass
class KVCache:
    dimension: int
    max_tokens: int
    keys: list[list[float]] = field(default_factory=list)
    values: list[list[float]] = field(default_factory=list)

    def __post_init__(self):
        if self.dimension < 1 or self.max_tokens < 1:
            raise ValueError("invalid cache limits")

    def append(self, key: list[float], value: list[float]) -> None:
        if len(key) != self.dimension or len(value) != self.dimension:
            raise ValueError("cache vector dimension mismatch")
        if len(self.keys) >= self.max_tokens:
            raise MemoryError("KV cache token budget exhausted")
        if any(not isfinite(x) for x in key + value):
            raise ValueError("nonfinite cache vector")
        self.keys.append(list(key))
        self.values.append(list(value))

    def attend(self, query: list[float]) -> list[float]:
        if not self.keys:
            raise ValueError("empty KV cache")
        logits = [dot(query, k) / sqrt(self.dimension) for k in self.keys]
        probabilities = softmax(logits)
        return [sum(p * v[i] for p, v in zip(probabilities, self.values))
                for i in range(self.dimension)]


def causal_attention(queries: list[list[float]], keys: list[list[float]],
                     values: list[list[float]]) -> list[list[float]]:
    """Each query at index i can attend only to keys at indices <= i."""
    if len(queries) != len(keys) or len(keys) != len(values):
        raise ValueError("sequence length mismatch")
    if not queries:
        return []
    cache = KVCache(len(queries[0]), len(queries))
    result = []
    for q, k, v in zip(queries, keys, values):
        cache.append(k, v)
        result.append(cache.attend(q))
    return result
