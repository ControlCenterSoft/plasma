"""Verified private model snapshot for Plasma file-backed CPU execution.

Copies a trusted asset into a private temporary directory and verifies the
copy before exposing it. No GPU transfer or model execution occurs here.
"""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import hmac
import os


@contextmanager
def verified_snapshot(source: str, expected_digest: str, expected_size: int,
                      chunk_bytes: int = 1024 * 1024):
    """Yield a verified private copy, removed automatically on context exit.

    Callers must finish all reads before exiting the context. The expected
    digest must come from a trusted source; the copy must not be modified.
    """
    if expected_size < 0 or chunk_bytes < 1:
        raise ValueError("invalid snapshot limits")
    if len(expected_digest) != 64 or any(c not in "0123456789abcdef" for c in expected_digest):
        raise ValueError("invalid SHA-256 digest")
    with TemporaryDirectory(prefix="plasma-verified-") as directory:
        dest = Path(directory) / "asset.bin"
        digest = sha256()
        total = 0
        with open(source, "rb") as reader, dest.open("xb") as writer:
            while True:
                data = reader.read(chunk_bytes)
                if not data:
                    break
                total += len(data)
                if total > expected_size:
                    raise ValueError("asset exceeds declared size")
                digest.update(data)
                writer.write(data)
            writer.flush()
            os.fsync(writer.fileno())
        if total != expected_size or not hmac.compare_digest(digest.hexdigest(), expected_digest):
            raise ValueError("snapshot integrity mismatch")
        dest.chmod(0o400)
        yield dest
