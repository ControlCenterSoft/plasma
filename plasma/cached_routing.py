"""On-demand CPU MoE routing with a reusable decoded expert cache."""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from .cpu_reference import softmax, feedforward
from .expert_cache import ExpertCache
from .streamed import ExpertSpans


@dataclass(frozen=True)
class ExpertSource:
    path: str
    spans: ExpertSpans


def _identity(source: ExpertSource) -> str:
    """Best-effort identity for development; not a cryptographic integrity check."""
    path = Path(source.path).resolve(strict=True)
    stat = path.stat()
    spans = source.spans
    fields = tuple((s.offset, s.rows, s.cols) for s in
                   (spans.gate, spans.up, spans.down))
    return repr((str(path), stat.st_dev, stat.st_ino, stat.st_size,
                 stat.st_mtime_ns, fields))


def execute(x: list[float], logits: list[float],
            experts: list[ExpertSource], top_k: int,
            cache: ExpertCache) -> list[float]:
    """Route and evaluate selected experts, reusing cached CPU matrices."""
    if not x or any(not isfinite(v) for v in x):
        raise ValueError("invalid input")
    if len(experts) != len(logits) or not experts or not 1 <= top_k <= len(experts):
        raise ValueError("invalid routing dimensions")
    probabilities = softmax(logits)
    chosen = sorted(range(len(experts)),
                    key=lambda i: (-probabilities[i], i))[:top_k]
    denominator = sum(probabilities[i] for i in chosen)
    output = [0.0] * len(x)
    for index in chosen:
        source = experts[index]
        key = _identity(source)
        item = cache.get(key, source.path, source.spans)
        values = feedforward(x, item.gate, item.up, item.down)
        if len(values) != len(x):
            raise ValueError("expert output mismatch")
        weight = probabilities[index] / denominator
        for j, value in enumerate(values):
            output[j] += weight * value
    return output
