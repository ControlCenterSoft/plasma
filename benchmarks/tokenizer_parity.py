"""Compare a local GGUF tokenizer against independently recorded token IDs."""

import argparse
import json
from pathlib import Path

from plasma.gguf_index import read_gguf_index
from plasma.tokenizer import ByteBPETokenizer


MAX_CASE_FILE_BYTES = 2 * 1024 * 1024
MAX_CASES = 1000


def run(model_path: str | Path, cases_path: str | Path) -> dict:
    cases_path = Path(cases_path)
    with cases_path.open("rb") as source:
        payload = source.read(MAX_CASE_FILE_BYTES + 1)
    if len(payload) > MAX_CASE_FILE_BYTES:
        raise ValueError("tokenizer parity cases exceed supported bound")
    codec = ByteBPETokenizer(read_gguf_index(model_path).tokenizer_inventory())
    mismatches = []
    total = 0
    for line in payload.decode("utf-8").splitlines():
        if not line.strip():
            continue
        total += 1
        if total > MAX_CASES:
            raise ValueError("too many tokenizer parity cases")
        case = json.loads(line)
        if (not isinstance(case, dict) or not isinstance(case.get("text"), str)
                or not isinstance(case.get("ids"), list)
                or any(type(value) is not int or value < 0 for value in case["ids"])):
            raise ValueError(f"invalid tokenizer parity case {total}")
        allowed = case.get("allowed_special", [])
        if not isinstance(allowed, list) or any(not isinstance(value, str)
                                                for value in allowed):
            raise ValueError(f"invalid special token list in case {total}")
        actual = codec.encode(case["text"], allowed_special=frozenset(allowed))
        if actual != tuple(case["ids"]) or codec.decode(actual) != case["text"]:
            mismatches.append(total)
    if total == 0:
        raise ValueError("no tokenizer parity cases")
    return {"verified": not mismatches, "cases": total,
            "matched": total - len(mismatches), "mismatch_numbers": mismatches}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check Plasma token IDs against an independent oracle")
    parser.add_argument("--gguf", required=True, help="local GGUF file")
    parser.add_argument("--cases", required=True, help="JSONL with text, ids and optional allowed_special")
    args = parser.parse_args()
    result = run(args.gguf, args.cases)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["verified"] else 1)
