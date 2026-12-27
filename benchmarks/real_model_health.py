"""Read-only scale and byte screening of one routed expert in a GGUF file."""

import argparse
import json

from plasma.gguf_health import screen_selected_expert
from plasma.gguf_index import read_gguf_index


def run(path: str, layer: int, expert: int) -> dict:
    index = read_gguf_index(path)
    parts = tuple(screen_selected_expert(index, layer, expert, suffix)
                  for suffix in ("ffn_gate_exps.weight",
                                 "ffn_up_exps.weight",
                                 "ffn_down_exps.weight"))
    return {"layer": layer, "expert": expert,
            "parts": [{"tensor": part.tensor,
                       "type_code": part.type_code,
                       "inspected_rows": part.inspected_rows,
                       "inspected_units": part.inspected_units,
                       "nonzero_units": part.nonzero_units,
                       "nonzero_raw_bytes": part.nonzero_raw_bytes,
                       "verified_bytes": part.verified_bytes,
                       "windows": part.windows,
                       "peak_host_window_bytes": part.peak_host_window_bytes,
                       "all_zero_dequantization": part.all_zero_dequantization}
                      for part in parts],
            "any_proven_zero_path": any(part.all_zero_dequantization
                                         for part in parts),
            "full_model_validation": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--expert", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.file, args.layer, args.expert), indent=2))
