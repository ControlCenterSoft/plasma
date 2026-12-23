"""Bounded asynchronous file-range loader for Plasma.

Reads exact byte ranges into host memory; no GPU operations are performed.
"""
from concurrent.futures import ThreadPoolExecutor, Future
from dataclasses import dataclass
from pathlib import Path
import os
import threading


@dataclass(frozen=True)
class Block:
    path: str
    offset: int
    size: int


class StorageLoader:
    def __init__(self, max_workers: int = 2, max_inflight_bytes: int = 64 * 1024 * 1024):
        if max_workers < 1 or max_inflight_bytes < 1:
            raise ValueError("invalid loader limits")
        self._pool = ThreadPoolExecutor(max_workers=max_workers)
        self._limit = max_inflight_bytes
        self._pending = 0
        self._lock = threading.Lock()
        self._closed = False

    @property
    def pending_bytes(self) -> int:
        with self._lock:
            return self._pending

    def submit(self, block: Block) -> Future[bytes]:
        if block.offset < 0 or block.size <= 0 or block.size > self._limit:
            raise ValueError("invalid block range or size")
        with self._lock:
            if self._closed:
                raise RuntimeError("loader is closed")
            if self._pending + block.size > self._limit:
                raise BufferError("in-flight byte budget exhausted")
            self._pending += block.size
        try:
            future = self._pool.submit(self._read, block)
        except BaseException:
            with self._lock:
                self._pending -= block.size
            raise
        def release(_):
            with self._lock:
                self._pending -= block.size
        future.add_done_callback(release)
        return future

    @staticmethod
    def _read(block: Block) -> bytes:
        with open(Path(block.path), "rb") as f:
            f.seek(block.offset, os.SEEK_SET)
            result = f.read(block.size)
        if len(result) != block.size:
            raise EOFError("short read: weight block is incomplete")
        return result

    def close(self, wait: bool = True) -> None:
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=wait, cancel_futures=not wait)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
