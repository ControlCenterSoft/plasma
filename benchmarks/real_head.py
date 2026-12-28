"""Read-only two-model final-norm and selected-logit CPU probe."""

import argparse
import json
from math import isfinite
from random import Random

from plasma.gguf_index import read_gguf_index
from plasma.qwen35_head import selected_output_logits


def run(file_a: str, file_b: str, ids_a: tuple[int, ...], ids_b: tuple[int, ...],
        *, epsilon: float = 1e-6) -> dict:
    indices = (read_gguf_index(file_a), read_gguf_index(file_b))
    hidden = []
    for position, index in enumerate(indices):
        norm = next((tensor for tensor in index.tensors
                     if tensor.name == "output_norm.weight"), None)
        if norm is None or len(norm.dimensions) != 1:
            raise ValueError("missing Qwen35 output norm")
        random = Random(1729 + position)
        hidden.append(tuple(random.uniform(-1, 1)
                            for _ in range(norm.dimensions[0])))
    result = selected_output_logits(indices, tuple(hidden), (ids_a, ids_b), epsilon)
    if any(not isfinite(value) for values in result.logits for value in values):
        raise AssertionError("nonfinite selected logit")
    return {"models": 2,
            "candidate_logits": [
                [{"token_id": token_id, "logit": value}
                 for token_id, value in zip(ids, values)]
                for ids, values in zip(result.candidate_ids, result.logits)],
            "verified_row_windows_including_norm": result.windows,
            "parallel_candidate_windows": result.parallel_windows,
            "verified_weight_bytes": result.verified_weight_bytes,
            "peak_logical_staged_weight_ram_bytes": result.peak_logical_ram_budget_bytes,
            "epsilon_supplied_by_caller": epsilon,
            "final_hidden_inputs_are_synthetic": True,
            "independent_real_model_logit_oracle_verified": False,
            "complete_vocabulary_scored": False,
            "generated_tokens": 0,
            "full_model_inference": False}


def _ids(raw: str) -> tuple[int, ...]:
    try:
        return tuple(int(item) for item in raw.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated token IDs") from error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file_a")
    parser.add_argument("file_b")
    parser.add_argument("--ids-a", required=True, type=_ids)
    parser.add_argument("--ids-b", required=True, type=_ids)
    parser.add_argument("--epsilon", type=float, default=1e-6)
    args = parser.parse_args()
    print(json.dumps(run(args.file_a, args.file_b, args.ids_a, args.ids_b,
                         epsilon=args.epsilon), indent=2))
