"""Read-only two-model text-to-embedding CPU probe, without inference."""

import argparse
import json
from math import fsum

from plasma.gguf_index import read_gguf_index
from plasma.qwen35_embedding import embed_token_sequences
from plasma.tokenizer import ByteBPETokenizer


def run(file_a: str, file_b: str, text_a: str, text_b: str) -> dict:
    indices = (read_gguf_index(file_a), read_gguf_index(file_b))
    sequences = []
    for index, value in zip(indices, (text_a, text_b)):
        if not value:
            raise ValueError("embedding probe needs nonempty text")
        vocabulary = index.tokenizer_inventory()
        embedding = next((tensor for tensor in index.tensors
                          if tensor.name == "token_embd.weight"), None)
        if (embedding is None or len(embedding.dimensions) != 2 or
                embedding.dimensions[1] != len(vocabulary.tokens)):
            raise ValueError("embedding and tokenizer vocabulary differ")
        sequences.append(ByteBPETokenizer(vocabulary).encode(value))
    result = embed_token_sequences(indices, tuple(sequences))
    return {
        "models": 2,
        "token_ids": [list(sequence) for sequence in result.token_ids],
        "embedding_widths": [len(vectors[0]) for vectors in result.vectors],
        "verified_row_windows": result.windows,
        "parallel_row_windows": result.parallel_windows,
        "verified_selected_row_bytes": result.verified_row_bytes,
        "peak_logical_staged_weight_ram_bytes": result.peak_logical_ram_budget_bytes,
        "vector_checks": [[{"nonzero_values": sum(value != 0.0 for value in vector),
                            "l1": round(fsum(abs(value) for value in vector), 6)}
                           for vector in vectors] for vectors in result.vectors],
        "independent_real_model_embedding_oracle_verified": False,
        "full_model_inference": False,
        "generated_tokens": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file_a")
    parser.add_argument("file_b")
    parser.add_argument("--text-a", required=True)
    parser.add_argument("--text-b", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.file_a, args.file_b, args.text_a,
                         args.text_b), indent=2))
