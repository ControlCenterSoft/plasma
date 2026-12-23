"""Plasma CPU reference tensor operations.

Small, deterministic FP64-oriented Python reference for correctness tests.
Not an optimized kernel, model runner or tokenizer.
"""
from math import exp, isfinite


def matvec(matrix: list[list[float]], vector: list[float]) -> list[float]:
    """Dense matrix-vector multiplication with validated rectangular shape."""
    if not vector or any(not isfinite(x) for x in vector):
        raise ValueError("invalid input vector")
    width = len(vector)
    if any(len(row) != width or any(not isfinite(x) for x in row) for row in matrix):
        raise ValueError("invalid matrix")
    return [sum(a * b for a, b in zip(row, vector)) for row in matrix]


def softmax(values: list[float]) -> list[float]:
    """Numerically stabilized softmax."""
    if not values or any(not isfinite(x) for x in values):
        raise ValueError("invalid logits")
    pivot = max(values)
    numerators = [exp(x - pivot) for x in values]
    total = sum(numerators)
    return [x / total for x in numerators]


def silu(x: float) -> float:
    if not isfinite(x):
        raise ValueError("invalid activation")
    if x >= 0:
        return x / (1.0 + exp(-x))
    e = exp(x)
    return x * e / (1.0 + e)


def feedforward(x: list[float], gate: list[list[float]],
                up: list[list[float]], down: list[list[float]]) -> list[float]:
    """SwiGLU feed-forward block: down(silu(gate(x)) * up(x))."""
    g = matvec(gate, x)
    u = matvec(up, x)
    if len(g) != len(u):
        raise ValueError("mismatched hidden dimensions")
    return matvec(down, [silu(a) * b for a, b in zip(g, u)])


def routed_experts(x: list[float], router_logits: list[float],
                   experts: list[tuple[list[list[float]], list[list[float]],
                                       list[list[float]]]], top_k: int) -> list[float]:
    """Exact top-k routing with renormalized selected softmax probabilities.

    Stable ties prefer lower expert indices. Every selected expert is evaluated.
    """
    if not experts or len(router_logits) != len(experts) or not 1 <= top_k <= len(experts):
        raise ValueError("invalid routing dimensions")
    probabilities = softmax(router_logits)
    selected = sorted(range(len(experts)), key=lambda i: (-probabilities[i], i))[:top_k]
    normalizer = sum(probabilities[i] for i in selected)
    output = [0.0] * len(x)
    for i in selected:
        result = feedforward(x, *experts[i])
        if len(result) != len(x):
            raise ValueError("expert output dimension mismatch")
        weight = probabilities[i] / normalizer
        for j, value in enumerate(result):
            output[j] += weight * value
    return output
