"""Immutable file snapshot verification for Plasma model assets."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import hmac

@dataclass(frozen=True)
class VerifiedAsset:
    path: str
    size: int
    digest: str

def verify_file(path: str, expected_digest: str, expected_size: int,
                chunk_size: int = 1024 * 1024) -> VerifiedAsset:
    """Verify a full asset before admitting it for model use."""
    if expected_size < 0 or chunk_size < 1:
        raise ValueError("invalid verification limits")
    if len(expected_digest) != 64 or any(c not in "0123456789abcdef" for c in expected_digest):
        raise ValueError("expected SHA-256 must be lowercase hex")
    resolved = Path(path).resolve(strict=True)
    h = sha256()
    size = 0
    with resolved.open("rb") as stream:
        while True:
            data = stream.read(chunk_size)
            if not data:
                break
            size += len(data)
            if size > expected_size:
                raise ValueError("asset exceeds declared size")
            h.update(data)
    if size != expected_size or not hmac.compare_digest(h.hexdigest(), expected_digest):
        raise ValueError("asset integrity mismatch")
    return VerifiedAsset(str(resolved), size, h.hexdigest())
