"""Bounded, original CPU matrix-vector reference for selected GGUF tensors.

This is a numerical format check, not a full language-model decoder. The
caller owns a ModelPool lease for the complete evaluation. Quantized weights
are decoded directly from the verified host bytes without expanding a second
matrix in RAM.
"""

from dataclasses import dataclass
from math import isfinite
from struct import unpack_from

from .gguf_index import GGUFIndex
from .multimodel import ModelBlock, Resident


MAX_MATRIX_ELEMENTS = 4096
SUPPORTED_CPU_TYPES = frozenset((0, 1, 2, 8, 13, 14, 23))
# IQ4_XS has a fixed nonlinear 4-bit grid shared by its 32-value groups.
_IQ4_GRID = (-127, -104, -83, -65, -49, -35, -22, -10,
             1, 13, 25, 38, 53, 69, 89, 113)


@dataclass(frozen=True)
class GGUFMatrix:
    block: ModelBlock
    rows: int
    cols: int
    type_code: int

    def __post_init__(self):
        if (type(self.rows) is not int or type(self.cols) is not int
                or self.rows <= 0 or self.cols <= 0
                or self.rows * self.cols > MAX_MATRIX_ELEMENTS):
            raise ValueError("invalid bounded GGUF matrix shape")
        geometry = {0: (1, 4), 1: (1, 2), 2: (32, 18),
                    8: (32, 34), 13: (256, 176), 14: (256, 210),
                    23: (256, 136)}.get(self.type_code)
        if geometry is None:
            raise ValueError("unsupported GGUF matrix type")
        elements, width = geometry
        if self.cols % elements or self.block.size != self.rows * self.cols // elements * width:
            raise ValueError("invalid GGUF matrix block layout")

    def row_values(self, resident: Resident) -> tuple[float, ...]:
        """Decode one verified row for a bounded token embedding lookup.

        Only encodings with an independently exercised scalar path are
        accepted here. No full tensor or extra dequantized matrix is kept.
        """
        if self.rows != 1 or self.type_code not in (0, 1, 2, 8, 23):
            raise ValueError("unsupported single-row GGUF decoding")
        data = resident.data
        if data is None or len(data) != self.block.size:
            raise RuntimeError("verified host row bytes unavailable")
        values = [0.0] * self.cols
        if self.type_code in (0, 1):
            width, code = (4, "f") if self.type_code == 0 else (2, "e")
            for col in range(self.cols):
                values[col] = unpack_from("<" + code, data, col * width)[0]
        elif self.type_code == 2:
            for block in range(self.cols // 32):
                position = block * 18
                scale = unpack_from("<e", data, position)[0]
                for lane in range(16):
                    packed = data[position + 2 + lane]
                    values[block * 32 + lane] = scale * ((packed & 15) - 8)
                    values[block * 32 + lane + 16] = scale * ((packed >> 4) - 8)
        elif self.type_code == 8:
            for block in range(self.cols // 32):
                position = block * 34
                scale = unpack_from("<e", data, position)[0]
                for lane in range(32):
                    values[block * 32 + lane] = scale * unpack_from(
                        "<b", data, position + 2 + lane)[0]
        else:
            for block in range(self.cols // 256):
                position = block * 136
                base, upper = unpack_from("<eH", data, position)
                for group in range(8):
                    lower = data[position + 4 + group // 2]
                    lower = (lower >> (4 * (group % 2))) & 15
                    high = (upper >> (2 * group)) & 3
                    scale = base * (((high << 4) | lower) - 32)
                    start = block * 256 + group * 32
                    for lane in range(16):
                        packed = data[position + 8 + group * 16 + lane]
                        values[start + lane] = scale * _IQ4_GRID[packed & 15]
                        values[start + lane + 16] = scale * _IQ4_GRID[packed >> 4]
        if any(not isfinite(value) for value in values):
            raise ValueError("nonfinite GGUF embedding value")
        return tuple(values)

    def matvec(self, resident: Resident, vector: tuple[float, ...]) -> tuple[float, ...]:
        """Evaluate a bounded known-encoding matrix against a finite vector."""
        if (len(vector) != self.cols or
                any(not isfinite(value) for value in vector)):
            raise ValueError("invalid matrix input")
        data = resident.data
        if data is None:
            raise RuntimeError("CPU reference requires a leased host copy")
        if len(data) != self.block.size:
            raise ValueError("GGUF matrix payload length mismatch")
        output = []
        if self.type_code in (0, 1):
            width, format_code = (4, "f") if self.type_code == 0 else (2, "e")
            for row in range(self.rows):
                result = 0.0
                for col, value in enumerate(vector):
                    weight = unpack_from("<" + format_code, data,
                                         (row * self.cols + col) * width)[0]
                    if not isfinite(weight):
                        raise ValueError("nonfinite GGUF weight")
                    result += weight * value
                if not isfinite(result):
                    raise ValueError("nonfinite GGUF output")
                output.append(result)
        elif self.type_code == 2:
            blocks_per_row = self.cols // 32
            for row in range(self.rows):
                result = 0.0
                for block in range(blocks_per_row):
                    position = (row * blocks_per_row + block) * 18
                    scale = unpack_from("<e", data, position)[0]
                    if not isfinite(scale):
                        raise ValueError("nonfinite GGUF quantization scale")
                    start = block * 32
                    for lane in range(16):
                        packed = data[position + 2 + lane]
                        result += scale * ((packed & 15) - 8) * vector[start + lane]
                        result += scale * ((packed >> 4) - 8) * vector[start + lane + 16]
                if not isfinite(result):
                    raise ValueError("nonfinite GGUF output")
                output.append(result)
        elif self.type_code == 8:
            blocks_per_row = self.cols // 32
            for row in range(self.rows):
                result = 0.0
                for block in range(blocks_per_row):
                    position = (row * blocks_per_row + block) * 34
                    scale = unpack_from("<e", data, position)[0]
                    if not isfinite(scale):
                        raise ValueError("nonfinite GGUF quantization scale")
                    for lane in range(32):
                        quant = data[position + 2 + lane]
                        signed = quant if quant < 128 else quant - 256
                        result += scale * signed * vector[block * 32 + lane]
                if not isfinite(result):
                    raise ValueError("nonfinite GGUF output")
                output.append(result)
        elif self.type_code == 13:
            blocks_per_row = self.cols // 256
            for row in range(self.rows):
                result = 0.0
                for block in range(blocks_per_row):
                    position = (row * blocks_per_row + block) * 176
                    delta, minimum = unpack_from("<ee", data, position)
                    if not isfinite(delta) or not isfinite(minimum):
                        raise ValueError("nonfinite GGUF quantization scale")
                    # Eight groups of 32; the 12-byte table packs two
                    # six-bit coefficients per group (scale and minimum).
                    for group in range(8):
                        if group < 4:
                            scale = data[position + 4 + group] & 63
                            offset = data[position + 8 + group] & 63
                        else:
                            suffix = group - 4
                            scale = ((data[position + 12 + suffix] & 15) |
                                     ((data[position + 4 + suffix] >> 6) << 4))
                            offset = ((data[position + 12 + suffix] >> 4) |
                                      ((data[position + 8 + suffix] >> 6) << 4))
                        for lane in range(32):
                            packed = data[position + 48 + (group // 2) * 32 + lane]
                            low = (packed >> (4 * (group % 2))) & 15
                            high = (data[position + 16 + lane] >> group) & 1
                            weight = delta * scale * (low | (high << 4)) - minimum * offset
                            result += weight * vector[block * 256 + group * 32 + lane]
                if not isfinite(result):
                    raise ValueError("nonfinite GGUF output")
                output.append(result)
        elif self.type_code == 14:
            blocks_per_row = self.cols // 256
            for row in range(self.rows):
                result = 0.0
                for block in range(blocks_per_row):
                    position = (row * blocks_per_row + block) * 210
                    delta = unpack_from("<e", data, position + 208)[0]
                    if not isfinite(delta):
                        raise ValueError("nonfinite GGUF quantization scale")
                    # Eight groups of 32. Each contains two signed 16-value
                    # subscales; low nibbles and high two-bit fields are
                    # stored in separate byte planes.
                    for group in range(8):
                        scale_left = data[position + 192 + 2 * group]
                        scale_right = data[position + 193 + 2 * group]
                        scales = (scale_left if scale_left < 128 else scale_left - 256,
                                  scale_right if scale_right < 128 else scale_right - 256)
                        for lane in range(32):
                            packed = data[position + (group // 4) * 64 +
                                          (group % 2) * 32 + lane]
                            low = (packed >> (4 * ((group % 4) // 2))) & 15
                            high = (data[position + 128 + (group // 4) * 32 + lane]
                                    >> (2 * (group % 4))) & 3
                            weight = delta * scales[lane // 16] * ((low | (high << 4)) - 32)
                            result += weight * vector[block * 256 + group * 32 + lane]
                if not isfinite(result):
                    raise ValueError("nonfinite GGUF output")
                output.append(result)
        elif self.type_code == 23:
            blocks_per_row = self.cols // 256
            for row in range(self.rows):
                result = 0.0
                for block in range(blocks_per_row):
                    position = (row * blocks_per_row + block) * 136
                    base = unpack_from("<e", data, position)[0]
                    if not isfinite(base):
                        raise ValueError("nonfinite GGUF quantization scale")
                    upper = unpack_from("<H", data, position + 2)[0]
                    for group in range(8):
                        lower = data[position + 4 + group // 2]
                        low_nibble = (lower >> (4 * (group % 2))) & 15
                        high_bits = (upper >> (2 * group)) & 3
                        scale = base * ((high_bits << 4 | low_nibble) - 32)
                        group_start = block * 256 + group * 32
                        packed_start = position + 8 + group * 16
                        for lane in range(16):
                            pair = data[packed_start + lane]
                            result += scale * _IQ4_GRID[pair & 15] * vector[group_start + lane]
                            result += scale * _IQ4_GRID[pair >> 4] * vector[group_start + lane + 16]
                if not isfinite(result):
                    raise ValueError("nonfinite GGUF output")
                output.append(result)
        else:
            raise ValueError("unsupported GGUF matrix type")
        return tuple(output)


def matrix_from_index(index: GGUFIndex, model: str, tensor_name: str) -> GGUFMatrix:
    """Select a small 2D tensor; index.block hashes its exact file payload."""
    tensor = next((item for item in index.tensors if item.name == tensor_name), None)
    if tensor is None or tensor.type_code not in SUPPORTED_CPU_TYPES:
        raise ValueError("unsupported GGUF matrix tensor")
    if len(tensor.dimensions) != 2 or not tensor.exact_payload_size:
        raise ValueError("GGUF matrix requires exact 2D payload")
    cols, rows = tensor.dimensions
    if rows * cols > MAX_MATRIX_ELEMENTS:
        raise ValueError("GGUF CPU reference matrix exceeds bound")
    if tensor.type_code in (2, 8, 13, 14, 23) and cols % (
            256 if tensor.type_code in (13, 14, 23) else 32):
        raise ValueError("quantized row is not block aligned")
    return GGUFMatrix(index.block(model, tensor_name), rows, cols, tensor.type_code)


def matrix_rows_from_index(index: GGUFIndex, model: str, tensor_name: str,
                           first_row: int, row_count: int) -> GGUFMatrix:
    """Evaluate selected rows of a large tensor without staging it all."""
    tensor = next((item for item in index.tensors if item.name == tensor_name), None)
    if tensor is None or tensor.type_code not in SUPPORTED_CPU_TYPES:
        raise ValueError("unsupported GGUF matrix tensor")
    if len(tensor.dimensions) != 2 or not tensor.exact_payload_size:
        raise ValueError("GGUF matrix requires exact 2D payload")
    cols = tensor.dimensions[0]
    if (type(row_count) is not int or row_count > MAX_MATRIX_ELEMENTS // cols):
        raise ValueError("GGUF CPU reference matrix exceeds bound")
    return GGUFMatrix(index.block_rows(model, tensor_name, first_row, row_count),
                      row_count, cols, tensor.type_code)


def matrix_expert_rows_from_index(index: GGUFIndex, model: str, tensor_name: str,
                                  expert: int, first_row: int,
                                  row_count: int) -> GGUFMatrix:
    """Evaluate bounded rows from one expert of a 3D GGUF tensor."""
    tensor = next((item for item in index.tensors if item.name == tensor_name), None)
    if tensor is None or tensor.type_code not in SUPPORTED_CPU_TYPES:
        raise ValueError("unsupported GGUF expert matrix type")
    if len(tensor.dimensions) != 3 or not tensor.exact_payload_size:
        raise ValueError("GGUF expert matrix requires exact 3D payload")
    cols = tensor.dimensions[0]
    if type(row_count) is not int or row_count > MAX_MATRIX_ELEMENTS // cols:
        raise ValueError("GGUF expert CPU reference matrix exceeds bound")
    return GGUFMatrix(index.block_expert_rows(model, tensor_name, expert,
                                               first_row, row_count),
                      row_count, cols, tensor.type_code)
