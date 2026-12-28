"""Bounded multi-model lookup of verified Qwen35 token-embedding rows.

Each wave loads at most one row per model into the same shared RAM pool.
The returned CPU vectors are input data for a future layer executor, not a
language-model forward pass or an inference result.
"""

from dataclasses import dataclass
from os import stat

from .gguf_index import GGUFIndex
from .gguf_matrix import GGUFMatrix, matrix_rows_from_index
from .multimodel import ModelPool
from .task_placement import Demand, Task, use_tasks


MAX_MODELS = 8
MAX_TOKENS_PER_MODEL = 32
MAX_EMBEDDING_WIDTH = 4096
_DECODABLE_ROWS = frozenset((0, 1, 2, 8, 23))


@dataclass(frozen=True)
class EmbeddingBatch:
    vectors: tuple[tuple[tuple[float, ...], ...], ...]
    token_ids: tuple[tuple[int, ...], ...]
    windows: int
    parallel_windows: int
    verified_row_bytes: int
    peak_logical_ram_budget_bytes: int


def _validate(indices: tuple[GGUFIndex, ...],
              sequences: tuple[tuple[int, ...], ...]) -> tuple[int, ...]:
    if (not 2 <= len(indices) <= MAX_MODELS or len(indices) != len(sequences)
            or any(index.architecture != "qwen35moe" for index in indices)
            or any(type(sequence) is not tuple or
                   not 1 <= len(sequence) <= MAX_TOKENS_PER_MODEL
                   for sequence in sequences)):
        raise ValueError("invalid multi-model embedding request")
    # Distinct filenames can still be hard links to the same checkpoint.
    identities = [(info.st_dev, info.st_ino)
                  for info in (stat(index.path) for index in indices)]
    if len(set(identities)) != len(indices):
        raise ValueError("embedding models must be distinct files")
    widths = []
    for index, sequence in zip(indices, sequences):
        tensor = next((item for item in index.tensors
                       if item.name == "token_embd.weight"), None)
        if (tensor is None or len(tensor.dimensions) != 2 or
                not tensor.exact_payload_size or
                tensor.type_code not in _DECODABLE_ROWS or
                not 1 <= tensor.dimensions[0] <= MAX_EMBEDDING_WIDTH):
            raise ValueError("unsupported Qwen35 token embedding")
        width, vocabulary = tensor.dimensions
        if any(type(token_id) is not int or not 0 <= token_id < vocabulary
               for token_id in sequence):
            raise ValueError("token ID outside embedding vocabulary")
        widths.append(width)
    return tuple(widths)


def embed_token_sequences(indices: tuple[GGUFIndex, ...],
                          sequences: tuple[tuple[int, ...], ...]) -> EmbeddingBatch:
    """Return independently decoded token rows from two or more GGUF files.

    The hash of each selected row is checked again by the shared model pool.
    Logical RAM counts staged weight bytes, not Python output vectors.
    This function performs no text encoding, attention or token generation.
    """
    _validate(indices, sequences)
    first = tuple(matrix_rows_from_index(index, f"model-{number}",
                                         "token_embd.weight", sequence[0], 1)
                  for number, (index, sequence) in
                  enumerate(zip(indices, sequences), 1))
    budget = sum(matrix.block.size for matrix in first)
    outputs: list[list[tuple[float, ...]]] = [[] for _ in indices]
    verified = 0
    parallel = 0
    windows = max(map(len, sequences))
    with ModelPool(budget, 0, workers=min(len(indices), MAX_MODELS)) as pool:
        for position in range(windows):
            matrices: list[tuple[int, GGUFMatrix]] = []
            for number, (index, sequence) in enumerate(zip(indices, sequences), 1):
                if position < len(sequence):
                    matrix = matrix_rows_from_index(index, f"model-{number}",
                                                    "token_embd.weight",
                                                    sequence[position], 1)
                    matrices.append((number - 1, matrix))
                    verified += matrix.block.size
            tasks = [Task(f"embedding-{number}-{position}", matrix.block.model,
                          (Demand(matrix.block, 1.0),))
                     for number, matrix in matrices]
            with use_tasks(pool, tasks) as session:
                for number, matrix in matrices:
                    resident = session.blocks[(matrix.block.model, matrix.block.name)]
                    outputs[number].append(matrix.row_values(resident))
                pool.ledger.check()
            parallel += len(matrices) >= 2
        pool.ledger.check()
    return EmbeddingBatch(tuple(tuple(vectors) for vectors in outputs),
                          sequences, windows, parallel, verified, budget)
