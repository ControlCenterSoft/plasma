"""Independent, bounded GGUF v3 tensor-directory reader.

This indexes file spans for the shared weight pool. It does not interpret
quantized weights, tokenize text, or execute a model. Only little-endian v3
files are supported; unrecognized tensor encodings remain opaque spans.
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
DEFAULT_ALIGNMENT = 32
_HEADER = Struct("<4sIQQ")
_U32 = Struct("<I")
_U64 = Struct("<Q")
_VALUE_BYTES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4,
                6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_EXACT_TENSOR_BYTES = {0: 4, 1: 2}  # F32 and F16 only.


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

    def u64(self) -> int:
        return _U64.unpack(self.read(8))[0]

    def string(self, limit: int = MAX_STRING_BYTES) -> str:
        size = self.u64()
        if size > limit:
            raise ValueError("GGUF string exceeds supported bound")
        value = self.read(size).decode("utf-8")
        if "\x00" in value:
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
class GGUFIndex:
    path: str
    architecture: str
    alignment: int
    tensors: tuple[TensorSpan, ...]
    _signature: tuple[int, int, int, int]

    def block(self, model: str, tensor_name: str) -> ModelBlock:
        """Hash a selected span; the pool rechecks bytes on actual staging.

        For unknown encodings the span includes any alignment padding until
        the next tensor. Those bytes are staged but not decoded.
        """
        tensor = next((item for item in self.tensors if item.name == tensor_name), None)
        if tensor is None or not model:
            raise ValueError("unknown tensor or empty model name")
        digest = sha256()
        with open(self.path, "rb") as stream:
            if _signature(stream) != self._signature:
                raise RuntimeError("GGUF file changed after indexing")
            stream.seek(tensor.offset)
            remaining = tensor.size
            while remaining:
                chunk = stream.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise EOFError("truncated GGUF tensor")
                digest.update(chunk)
                remaining -= len(chunk)
            if _signature(stream) != self._signature:
                raise RuntimeError("GGUF file changed during hashing")
        return ModelBlock(model, tensor.name, self.path, tensor.offset,
                          tensor.size, digest.hexdigest())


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
            else:
                reader.skip_value(kind)
        if not architecture or any(not ("a" <= char <= "z" or "0" <= char <= "9")
                                   for char in architecture):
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
            width = _EXACT_TENSOR_BYTES.get(type_code)
            payload = width
            if payload is not None:
                for size in shape:
                    payload *= size
                    if payload > extent:
                        raise ValueError("truncated or overlapping GGUF tensor")
            spans.append(TensorSpan(name, shape, type_code, start,
                                    payload if payload is not None else extent,
                                    payload is not None))
        if _signature(stream) != signature:
            raise RuntimeError("GGUF file changed during indexing")
        return GGUFIndex(str(path), architecture, alignment,
                         tuple(spans), signature)
