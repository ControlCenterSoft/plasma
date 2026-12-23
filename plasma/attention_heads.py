"""CPU reference for rotary embeddings and grouped-query attention."""
from dataclasses import dataclass, field
from math import cos, sin, sqrt, isfinite
from .cpu_reference import softmax

def rotary(vector: list[float], position: int, base: float = 10000.0) -> list[float]:
    if position < 0 or not vector or len(vector) % 2 or base <= 1 or not isfinite(base):
        raise ValueError("invalid rotary configuration")
    if any(not isfinite(x) for x in vector):
        raise ValueError("nonfinite vector")
    width = len(vector)
    result = list(vector)
    for i in range(0, width, 2):
        angle = position / (base ** (i / width))
        c, s = cos(angle), sin(angle)
        result[i] = vector[i] * c - vector[i + 1] * s
        result[i + 1] = vector[i] * s + vector[i + 1] * c
    return result

@dataclass
class GroupedKV:
    query_heads: int
    kv_heads: int
    head_dim: int
    max_tokens: int
    keys: list[list[list[float]]] = field(default_factory=list)
    values: list[list[list[float]]] = field(default_factory=list)

    def __post_init__(self):
        if min(self.query_heads, self.kv_heads, self.head_dim, self.max_tokens) <= 0 or self.query_heads % self.kv_heads:
            raise ValueError("invalid head configuration")
        if self.head_dim % 2:
            raise ValueError("rotary head dimension must be even")

    def append(self, keys: list[list[float]], values: list[list[float]]) -> None:
        if len(self.keys) >= self.max_tokens:
            raise MemoryError("token budget exhausted")
        if len(keys) != self.kv_heads or len(values) != self.kv_heads:
            raise ValueError("incorrect KV head count")
        if any(len(v) != self.head_dim or any(not isfinite(x) for x in v) for v in keys + values):
            raise ValueError("invalid KV vectors")
        self.keys.append([list(v) for v in keys])
        self.values.append([list(v) for v in values])

    def attend(self, queries: list[list[float]]) -> list[list[float]]:
        if not self.keys:
            raise ValueError("empty cache")
        if len(queries) != self.query_heads or any(len(q) != self.head_dim or any(not isfinite(x) for x in q) for q in queries):
            raise ValueError("invalid query heads")
        group_size = self.query_heads // self.kv_heads
        outputs = []
        for h, query in enumerate(queries):
            kv = h // group_size
            logits = [sum(a*b for a,b in zip(query, token[kv])) / sqrt(self.head_dim) for token in self.keys]
            weights = softmax(logits)
            outputs.append([sum(p * token[kv][j] for p, token in zip(weights, self.values)) for j in range(self.head_dim)])
        return outputs

    def step(self, queries: list[list[float]], keys: list[list[float]], values: list[list[float]], *, apply_rotary: bool = True) -> list[list[float]]:
        position = len(self.keys)
        if len(queries) != self.query_heads or any(len(q) != self.head_dim or any(not isfinite(x) for x in q) for q in queries):
            raise ValueError("invalid query heads")
        if len(keys) != self.kv_heads or len(values) != self.kv_heads or any(len(v) != self.head_dim or any(not isfinite(x) for x in v) for v in keys + values):
            raise ValueError("invalid KV heads")
        q = [rotary(v, position) for v in queries] if apply_rotary else queries
        k = [rotary(v, position) for v in keys] if apply_rotary else keys
        self.append(k, values)
        return self.attend(q)
