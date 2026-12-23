# Bounded asynchronous host-storage loader

Plasma now includes a real file-range reader. It uses a bounded thread pool
and an in-flight byte budget, and returns futures containing exact byte ranges.

A short read or missing file raises an exception. Completion and failure both
release reserved in-flight bytes. This is host-memory I/O only; it does not
allocate CUDA memory or decode model formats.

## Verify

`python -m unittest discover -s tests -v`

## Safety and limitations

- Callers must supply trusted paths and validated model manifests.
- The in-flight budget controls queued read sizes, not memory retained by
  completed futures or Python process-wide memory consumption.
- Cancellation of a running read does not interrupt the underlying OS read.
- Files can change between submission and completion; production use needs
  immutable model snapshots, integrity hashes and file-size checks.
- No GPU transfer, pinned-memory allocator, tensor decoder, or inference yet.

## Next steps

Integrate file integrity metadata, transactional residency completion after
successful reads, cancellation policies and pinned host-to-device transfers.
