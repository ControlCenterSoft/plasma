"""Independent, bounded GGUF v3 tensor-directory reader.

This indexes file spans for the shared weight pool and can inspect embedded
tokenizer metadata. It does not interpret quantized weights, tokenize text,
or execute a model. Only little-endian v3 files are supported; unrecognized
tensor encodings remain opaque spans.
"""

from dataclasses import dataclass
from hashlib import sha256
from os import fstat
from pathlib import Path
from struct import Struct

from .multimodel import ModelBlock


MAX_HEADER_BYTES = 128 * 1024 * 1024
MAX_ENTRIES = 1_000_000
MAX_ARRAY_ITEMS = 2_000_000
MAX_STRING_BYTES = 1024 * 1024
MAX_TOKENIZER_BYTES = 64 * 1024 * 1024
MAX_TOKENIZER_ITEMS = 512_000
DEFAULT_ALIGNMENT = 32
_HEADER = Struct("<4sIQQ")
_U32 = Struct("<I")
_U16 = Struct("<H")
_U64 = Struct("<Q")
_I32 = Struct("<i")
_F32 = Struct("<f")
_VALUE_BYTES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4,
                6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
# GGUF v3 block geometries. Q5_K/Q6_K can be indexed and staged exactly,
# but this reader does not decode their quantized arithmetic.
_EXACT_TENSOR_BLOCKS = {0: (1, 4), 1: (1, 2), 2: (32, 18),
                        8: (32, 34), 13: (256, 176), 14: (256, 210),
                        23: (256, 136)}
MAX_ROW_SLICE_BYTES = 64 * 1024 * 1024
_TOKENIZER_ARRAYS = {"tokens": 8, "merges": 8, "added_tokens": 8, "scores": 6,
                     "token_type": 5}
_TOKENIZER_STRINGS = {"model", "pre"}
_TOKENIZER_FLAGS = {"add_bos_token", "add_eos_token"}
_TOKENIZER_IDS = {"bos_token_id", "eos_token_id", "unknown_token_id",
                  "separator_token_id", "padding_token_id", "unk_token_id",
                  "sep_token_id", "pad_token_id"}


def _align(value: int, alignment: int) -> int:
    return value + (-value % alignment)


class _Reader:
    def __init__(self, stream, file_size: int):
        self.stream = stream
        self.limit = min(file_size, MAX_HEADER_BYTES)

    def read(self, size: int) -> bytes:
        if size < 0 or self.stream.tell() + size > self.limit:
            raise ValueError("GGUF header exceeds supported bound")
        data = self.stream.read(size)
        if len(data) != size:
            raise EOFError("truncated GGUF header")
        return data

    def skip(self, size: int) -> None:
        if size < 0 or self.stream.tell() + size > self.limit:
            raise ValueError("GGUF metadata exceeds supported bound")
        self.stream.seek(size, 1)

    def u32(self) -> int:
        return _U32.unpack(self.read(4))[0]

    def u16(self) -> int:
        return _U16.unpack(self.read(2))[0]

    def i32(self) -> int:
        return _I32.unpack(self.read(4))[0]

    def u64(self) -> int:
        return _U64.unpack(self.read(8))[0]

    def string(self, limit: int = MAX_STRING_BYTES,
               *, allow_nul: bool = False) -> str:
        size = self.u64()
        if size > limit:
            raise ValueError("GGUF string exceeds supported bound")
        value = self.read(size).decode("utf-8")
        if not allow_nul and "\x00" in value:
            raise ValueError("NUL in GGUF name")
        return value

    def skip_value(self, kind: int, depth: int = 0) -> None:
        if depth > 4:
            raise ValueError("GGUF metadata nesting exceeds supported bound")
        if kind in _VALUE_BYTES:
            self.skip(_VALUE_BYTES[kind])
        elif kind == 8:
            size = self.u64()
            if size > MAX_STRING_BYTES:
                raise ValueError("GGUF metadata string exceeds supported bound")
            self.skip(size)
        elif kind == 9:
            item_kind, count = self.u32(), self.u64()
            if count > MAX_ARRAY_ITEMS:
                raise ValueError("GGUF metadata array exceeds supported bound")
            if item_kind in _VALUE_BYTES:
                self.skip(count * _VALUE_BYTES[item_kind])
            else:
                for _ in range(count):
                    self.skip_value(item_kind, depth + 1)
        else:
            raise ValueError("unsupported GGUF metadata type")


@dataclass(frozen=True)
class TensorSpan:
    name: str
    dimensions: tuple[int, ...]
    type_code: int
    offset: int
    size: int
    exact_payload_size: bool


@dataclass(frozen=True)
class _MetadataSpan:
    kind: int
    start: int
    end: int


@dataclass(frozen=True)
class TokenizerInventory:
    """Validated metadata only; no encode/decode behavior is implied."""

    model: str
    pre: str | None
    tokens: tuple[str, ...]
    merges: tuple[str, ...]
    scores: tuple[float, ...] | None
    token_types: tuple[int, ...] | None
    special_ids: tuple[tuple[str, int], ...]
    added_tokens: tuple[str, ...] = ()
    add_bos: bool = False
    add_eos: bool = False


@dataclass(frozen=True)
class GGUFSplit:
    number: int
    count: int
    tensor_count: int


@dataclass(frozen=True)
class GGUFIndex:
    path: str
    architecture: str
    alignment: int
    tensors: tuple[TensorSpan, ...]
    _signature: tuple[int, int, int, int]
    _tokenizer_spans: tuple[tuple[str, _MetadataSpan], ...]
    split: GGUFSplit | None = None

    def block(self, model: str, tensor_name: str) -> ModelBlock:
        """Hash a selected span; the pool rechecks bytes on actual staging.

        For unknown encodings the span includes any alignment padding until
        the next tensor. Those bytes are staged but not decoded.
        """
        tensor = next((item for item in self.tensors if item.name == tensor_name), None)
        if tensor is None or not model:
            raise ValueError("unknown tensor or empty model name")
        return self._verified_block(model, tensor.name, tensor.offset, tensor.size)

    def block_rows(self, model: str, tensor_name: str,
                   first_row: int, row_count: int) -> ModelBlock:
        """Hash only whole rows of a known 2D encoding, at most 64 MiB.

        The selected bytes are independently verified on staging. Unknown
        quantization layouts cannot be divided into addressable rows.
        """
        tensor = next((item for item in self.tensors if item.name == tensor_name), None)
        if tensor is None or not model or len(tensor.dimensions) != 2 or not tensor.exact_payload_size:
            raise ValueError("unsupported GGUF row selection")
        if (type(first_row) is not int or type(row_count) is not int
                or first_row < 0 or row_count <= 0
                or first_row + row_count > tensor.dimensions[1]):
            raise ValueError("GGUF row selection outside tensor")
        elements, width = _EXACT_TENSOR_BLOCKS[tensor.type_code]
        columns = tensor.dimensions[0]
        if columns % elements:
            raise ValueError("GGUF row is not block aligned")
        stride = columns // elements * width
        size = row_count * stride
        if size > MAX_ROW_SLICE_BYTES:
            raise ValueError("GGUF row selection exceeds bound")
        offset = tensor.offset + first_row * stride
        if offset + size > tensor.offset + tensor.size:
            raise ValueError("GGUF row selection exceeds payload")
        name = f"{tensor.name}@rows[{first_row}:{first_row + row_count}]"
        return self._verified_block(model, name, offset, size)

    def block_expert_rows(self, model: str, tensor_name: str,
                          expert: int, first_row: int, row_count: int) -> ModelBlock:
        """Hash only selected rows of one expert in an exact 3D tensor.

        GGUF dimensions are (columns, rows per expert, experts). Selecting a
        slice never hashes or stages the other experts in the tensor.
        """
        tensor = next((item for item in self.tensors if item.name == tensor_name), None)
        if (tensor is None or not model or len(tensor.dimensions) != 3 or
                not tensor.exact_payload_size or tensor.type_code not in _EXACT_TENSOR_BLOCKS):
            raise ValueError("unsupported GGUF expert row selection")
        columns, rows, experts = tensor.dimensions
        if (type(expert) is not int or type(first_row) is not int or
                type(row_count) is not int or not 0 <= expert < experts or
                first_row < 0 or row_count <= 0 or first_row + row_count > rows):
            raise ValueError("GGUF expert row selection outside tensor")
        elements, width = _EXACT_TENSOR_BLOCKS[tensor.type_code]
        if columns % elements:
            raise ValueError("GGUF expert row is not block aligned")
        stride = columns // elements * width
        size = row_count * stride
        if size > MAX_ROW_SLICE_BYTES:
            raise ValueError("GGUF expert row selection exceeds bound")
        offset = tensor.offset + (expert * rows + first_row) * stride
        if offset + size > tensor.offset + tensor.size:
            raise ValueError("GGUF expert row selection exceeds payload")
        name = f"{tensor.name}@expert[{expert}]rows[{first_row}:{first_row + row_count}]"
        return self._verified_block(model, name, offset, size)

    def _verified_block(self, model: str, name: str,
                        offset: int, size: int) -> ModelBlock:
        digest = sha256()
        with open(self.path, "rb") as stream:
            if _signature(stream) != self._signature:
                raise RuntimeError("GGUF file changed after indexing")
            stream.seek(offset)
            remaining = size
            while remaining:
                chunk = stream.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise EOFError("truncated GGUF tensor")
                digest.update(chunk)
                remaining -= len(chunk)
            if _signature(stream) != self._signature:
                raise RuntimeError("GGUF file changed during hashing")
        return ModelBlock(model, name, self.path, offset,
                          size, digest.hexdigest())

    def tokenizer_inventory(self) -> TokenizerInventory:
        """Read bounded embedded vocabulary metadata from the indexed file.

        Tokens are returned in ID order. Their strings and merge rules do not
        by themselves define text preprocessing, encoding, or decoding.
        """
        spans = dict(self._tokenizer_spans)
        if "model" not in spans or "tokens" not in spans:
            raise ValueError("GGUF tokenizer model or vocabulary is missing")
        if sum(span.end - span.start for span in spans.values()) > MAX_TOKENIZER_BYTES:
            raise ValueError("GGUF tokenizer metadata exceeds supported bound")
        values: dict[str, object] = {}
        with open(self.path, "rb") as stream:
            if _signature(stream) != self._signature:
                raise RuntimeError("GGUF file changed after indexing")
            for name, span in spans.items():
                reader = _Reader(stream, self._signature[2])
                reader.limit = span.end
                stream.seek(span.start)
                if name in _TOKENIZER_STRINGS:
                    if span.kind != 8:
                        raise ValueError("invalid GGUF tokenizer string type")
                    values[name] = reader.string()
                elif name in _TOKENIZER_IDS:
                    if span.kind != 4:
                        raise ValueError("invalid GGUF tokenizer ID type")
                    values[name] = reader.u32()
                elif name in _TOKENIZER_FLAGS:
                    if span.kind != 7:
                        raise ValueError("invalid GGUF tokenizer flag type")
                    flag = reader.read(1)[0]
                    if flag not in (0, 1):
                        raise ValueError("invalid GGUF tokenizer flag value")
                    values[name] = bool(flag)
                elif name in _TOKENIZER_ARRAYS:
                    if span.kind != 9:
                        raise ValueError("invalid GGUF tokenizer array type")
                    item_kind, count = reader.u32(), reader.u64()
                    if item_kind != _TOKENIZER_ARRAYS[name] or count > MAX_TOKENIZER_ITEMS:
                        raise ValueError("invalid GGUF tokenizer array items")
                    if item_kind == 8:
                        values[name] = tuple(reader.string(allow_nul=True)
                                             for _ in range(count))
                    elif item_kind == 5:
                        values[name] = tuple(_I32.unpack(reader.read(4))[0]
                                             for _ in range(count))
                    else:
                        values[name] = tuple(_F32.unpack(reader.read(4))[0]
                                             for _ in range(count))
                if stream.tell() != span.end:
                    raise ValueError("GGUF tokenizer metadata length mismatch")
            if _signature(stream) != self._signature:
                raise RuntimeError("GGUF file changed during tokenizer read")
        model = values["model"]
        tokens = values["tokens"]
        if not isinstance(model, str) or not model or not isinstance(tokens, tuple) or not tokens:
            raise ValueError("empty GGUF tokenizer")
        for name in ("scores", "token_type"):
            if name in values and len(values[name]) != len(tokens):
                raise ValueError("GGUF tokenizer array length mismatch")
        special_ids = tuple(sorted((name, values[name]) for name in _TOKENIZER_IDS
                                   if name in values))
        if any(value >= len(tokens) for _, value in special_ids):
            raise ValueError("GGUF tokenizer special ID outside vocabulary")
        return TokenizerInventory(model, values.get("pre"), tokens,
                                  values.get("merges", ()), values.get("scores"),
                                  values.get("token_type"), special_ids,
                                  values.get("added_tokens", ()),
                                  values.get("add_bos_token", False),
                                  values.get("add_eos_token", False))


def _signature(stream) -> tuple[int, int, int, int]:
    value = fstat(stream.fileno())
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def read_gguf_index(path: str | Path) -> GGUFIndex:
    """Read and validate a bounded v3 directory without loading tensor data."""
    path = Path(path).resolve()
    with open(path, "rb") as stream:
        signature = _signature(stream)
        reader = _Reader(stream, signature[2])
        magic, version, tensor_count, metadata_count = _HEADER.unpack(
            reader.read(_HEADER.size))
        if magic != b"GGUF" or version != 3:
            raise ValueError("expected little-endian GGUF v3")
        if tensor_count > MAX_ENTRIES or metadata_count > MAX_ENTRIES:
            raise ValueError("GGUF directory exceeds supported bound")
        architecture = ""
        alignment = DEFAULT_ALIGNMENT
        seen_keys: set[str] = set()
        tokenizer_spans: list[tuple[str, _MetadataSpan]] = []
        split_values: dict[str, int] = {}
        for _ in range(metadata_count):
            key = reader.string(65535)
            kind = reader.u32()
            if not key or not key.isascii() or key in seen_keys:
                raise ValueError("empty or duplicate GGUF metadata key")
            seen_keys.add(key)
            if key == "general.architecture":
                if kind != 8:
                    raise ValueError("invalid architecture metadata")
                architecture = reader.string(64)
            elif key == "general.alignment":
                if kind != 4:
                    raise ValueError("invalid alignment metadata")
                alignment = reader.u32()
            elif key in ("split.no", "split.count", "split.tensors.count"):
                expected_kind = 5 if key == "split.tensors.count" else 2
                if kind != expected_kind:
                    raise ValueError("invalid GGUF split metadata type")
                split_values[key] = (reader.i32() if expected_kind == 5
                                     else reader.u16())
            else:
                start = stream.tell()
                reader.skip_value(kind)
                if key.startswith("tokenizer.ggml."):
                    name = key[len("tokenizer.ggml."):]
                    if (name in _TOKENIZER_ARRAYS or name in _TOKENIZER_STRINGS or
                            name in _TOKENIZER_IDS or name in _TOKENIZER_FLAGS):
                        tokenizer_spans.append((name, _MetadataSpan(
                            kind, start, stream.tell())))
        split = None
        if split_values:
            if set(split_values) != {"split.no", "split.count", "split.tensors.count"}:
                raise ValueError("incomplete GGUF split metadata")
            number, count, total = (split_values[key] for key in
                                    ("split.no", "split.count", "split.tensors.count"))
            if count == 0:
                # A merged checkpoint may retain split keys with a zero
                # count. Only the complete single-file form is accepted.
                if number != 0 or tensor_count != total or total <= 0:
                    raise ValueError("invalid merged GGUF split metadata")
            elif (1 <= count <= 4096 and 0 <= number < count and
                  tensor_count <= total <= MAX_ENTRIES and total > 0):
                split = GGUFSplit(number, count, total)
            else:
                raise ValueError("invalid GGUF split metadata")
        if ((not architecture and (split is None or split.number == 0)) or
                any(not ("a" <= char <= "z" or "0" <= char <= "9")
                    for char in architecture)):
            raise ValueError("missing or invalid GGUF architecture")
        if not 8 <= alignment <= 4096 or alignment % 8:
            raise ValueError("invalid GGUF alignment")
        records = []
        names: set[str] = set()
        for _ in range(tensor_count):
            name = reader.string(64)
            dimensions = reader.u32()
            if not name or name in names or not 1 <= dimensions <= 4:
                raise ValueError("invalid GGUF tensor name or shape")
            names.add(name)
            shape = tuple(reader.u64() for _ in range(dimensions))
            if any(not size for size in shape):
                raise ValueError("zero GGUF tensor dimension")
            type_code, relative = reader.u32(), reader.u64()
            if relative % alignment:
                raise ValueError("misaligned GGUF tensor")
            records.append((name, shape, type_code, relative))
        data_start = _align(stream.tell(), alignment)
        if data_start > signature[2]:
            raise EOFError("GGUF tensor data section is missing")
        ordered = sorted(records, key=lambda row: row[3])
        if len({record[3] for record in ordered}) != len(ordered):
            raise ValueError("overlapping GGUF tensor offsets")
        spans = []
        for index, (name, shape, type_code, relative) in enumerate(ordered):
            end = (ordered[index + 1][3] + data_start
                   if index + 1 < len(ordered) else signature[2])
            start = data_start + relative
            extent = end - start
            if extent <= 0:
                raise ValueError("GGUF tensor outside file")
            geometry = _EXACT_TENSOR_BLOCKS.get(type_code)
            payload = None
            if geometry is not None:
                elements = 1
                for size in shape:
                    elements *= size
                block_elements, block_bytes = geometry
                if elements % block_elements:
                    raise ValueError("GGUF tensor is not block aligned")
                payload = elements // block_elements * block_bytes
                if payload > extent:
                    raise ValueError("truncated or overlapping GGUF tensor")
            spans.append(TensorSpan(name, shape, type_code, start,
                                    payload if payload is not None else extent,
                                    payload is not None))
        if _signature(stream) != signature:
            raise RuntimeError("GGUF file changed during indexing")
        return GGUFIndex(str(path), architecture, alignment,
                         tuple(spans), signature, tuple(tokenizer_spans), split)
