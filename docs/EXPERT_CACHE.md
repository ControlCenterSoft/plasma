# Decoded CPU expert cache

Plasma includes a bounded LRU cache of decoded FP32 expert matrices.
On a miss it loads exactly the selected expert's gate, up and down matrices.
On a hit it reuses decoded matrices without reopening the backing file.

Run: `python -m unittest discover -s tests -v`

## Important limitations

- Cache accounting uses raw FP32 payload size, not actual Python object memory.
- The key must uniquely identify immutable file contents and matrix layout;
  callers must not reuse keys across modified files.
- This is a synchronous, single-threaded CPU cache.
- No pinning, asynchronous eviction, GPU residency, model manifest hashes,
  shared multi-request synchronization or physical memory guarantee.
- Large experts that exceed capacity execute without being cached.

## Next gates

Use a compact contiguous array representation for accurate memory accounting,
add immutable content identifiers, pin counts and concurrent access guards,
then integrate with the file-backed routed expert path.
