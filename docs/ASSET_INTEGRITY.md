# Plasma asset integrity

The verification utility streams a model asset in bounded chunks and checks
its declared byte size and SHA-256 digest before admitting it for use.

A digest verifies content only when the expected digest is obtained from a
trusted manifest. This utility does not authenticate manifest publishers.
Verification followed by reopening a mutable path remains vulnerable to
time-of-check/time-of-use changes. Production use must pin immutable file
descriptors or content-addressed snapshots throughout loading.

Run `python -m unittest discover -s tests -v`.

Next: signed model manifests, immutable asset handles, hash-aware cache keys,
and integration with streaming CPU execution and GPU transfers.
