"""Bounded, verified screening for degenerate selected GGUF expert weights.

A zero effective scale proves that an entire supported quantization block
decodes to zero. A nonzero scale does not prove a useful model or accurate
inference; this screening is deliberately narrower than model validation.
"""

from dataclasses import dataclass
from hashlib import sha256
import hmac
from math import isfinite
from struct import iter_unpack, unpack_from

from .gguf_index import GGUFIndex


MAX_HEALTH_WINDOW_BYTES = 64 * 1024
MAX_HEALTH_WINDOWS = 4096
_EXPERT_SUFFIXES = frozenset(("ffn_gate_exps.weight",
                              "ffn_up_exps.weight",
                              "ffn_down_exps.weight"))
# (elements per block, encoded bytes, effective scale offsets). F32/F16
# are scalar encodings and are handled below without a quantization scale.
_FORMATS = {0: (1, 4, ()), 1: (1, 2, ()), 2: (32, 18, (0,)),
            8: (32, 34, (0,)), 13: (256, 176, (0, 2)),
            14: (256, 210, (208,)), 23: (256, 136, (0,))}


@dataclass(frozen=True)
class ExpertHealth:
    tensor: str
    expert: int
    type_code: int
    inspected_rows: int
    inspected_units: int
    nonzero_units: int
    nonzero_raw_bytes: int
    verified_bytes: int
    windows: int
    peak_host_window_bytes: int
    all_zero_dequantization: bool


def screen_selected_expert(index: GGUFIndex, layer: int,
                           expert: int, suffix: str) -> ExpertHealth:
    """Inspect every row of one selected expert without loading its tensor.

    Each window is hashed by the index and checked again after a bounded
    read. For quantized types, count blocks with at least one nonzero
    effective base scale; for F32/F16, count finite nonzero scalar values.
    """
    if (type(layer) is not int or layer < 0 or
            type(expert) is not int or expert < 0 or
            type(suffix) is not str or suffix not in _EXPERT_SUFFIXES):
        raise ValueError("invalid expert screening request")
    name = f"blk.{layer}.{suffix}"
    tensor = next((entry for entry in index.tensors if entry.name == name), None)
    if (tensor is None or len(tensor.dimensions) != 3 or
            tensor.type_code not in _FORMATS or not tensor.exact_payload_size):
        raise ValueError("unsupported expert screening tensor")
    cols, rows, experts = tensor.dimensions
    elements, encoded, scale_offsets = _FORMATS[tensor.type_code]
    if (not 0 <= expert < experts or not 1 <= cols <= 65536 or
            not 1 <= rows <= 65536 or cols % elements):
        raise ValueError("invalid expert screening layout")
    row_bytes = cols // elements * encoded
    if (row_bytes > MAX_HEALTH_WINDOW_BYTES or
            tensor.size != row_bytes * rows * experts):
        raise ValueError("expert screening row exceeds bound or payload")
    rows_per_window = MAX_HEALTH_WINDOW_BYTES // row_bytes
    windows = (rows + rows_per_window - 1) // rows_per_window
    if windows > MAX_HEALTH_WINDOWS:
        raise ValueError("expert screening requires too many windows")

    total_units = nonzero_units = nonzero_raw_bytes = verified = 0
    peak = 0
    for first in range(0, rows, rows_per_window):
        count = min(rows_per_window, rows - first)
        block = index.block_expert_rows("health", name, expert, first, count)
        with open(index.path, "rb") as stream:
            stream.seek(block.offset)
            data = stream.read(block.size)
        if (len(data) != block.size or
                not hmac.compare_digest(sha256(data).hexdigest(), block.sha256_hex)):
            raise RuntimeError("GGUF expert changed during health scan")
        verified += len(data)
        peak = max(peak, len(data))
        nonzero_raw_bytes += len(data) - data.count(0)
        if tensor.type_code in (0, 1):
            code = "<f" if tensor.type_code == 0 else "<e"
            for value, in iter_unpack(code, data):
                if not isfinite(value):
                    raise ValueError("nonfinite GGUF expert weight")
                total_units += 1
                nonzero_units += value != 0.0
        else:
            for start in range(0, len(data), encoded):
                scales = tuple(unpack_from("<e", data, start + offset)[0]
                               for offset in scale_offsets)
                if any(not isfinite(scale) for scale in scales):
                    raise ValueError("nonfinite GGUF expert scale")
                total_units += 1
                nonzero_units += any(scale != 0.0 for scale in scales)
    return ExpertHealth(name, expert, tensor.type_code, rows, total_units,
                        nonzero_units, nonzero_raw_bytes, verified,
                        windows, peak, nonzero_units == 0)
