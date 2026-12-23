# Verified private asset snapshots

Plasma can copy a model asset into a private temporary directory while
computing SHA-256 incrementally. Only after matching the trusted expected
digest and exact size is the private copy exposed to the caller. The source
may then change without affecting that copy. The copy is removed when the
context manager exits.

Example:
```python
with verified_snapshot(source, trusted_sha256, expected_size) as path:
    # Finish all reads from path inside this context.
    ...
```

This protects against ordinary source-file changes after snapshot creation.
It does NOT guarantee protection against a malicious local process with
sufficient filesystem privileges, or callers mutating the snapshot.
The expected digest must come from an authenticated manifest. Disk space
must be provisioned for a complete copy; this is a correctness-first path,
not zero-copy or a high-throughput production loader.

Run `python -m unittest discover -s tests -v`.

Next: content-addressed immutable storage, verified descriptor lifetime,
model manifests, and integration into routed expert execution.
