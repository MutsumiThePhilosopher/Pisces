# Actual native shared workspace dedup candidate (review artifact, not applied)

The attached patch is applied only to a separate synthetic test checkout. It
implements an opt-in scheduling flag `shared_workspace_dedup`, false by default;
the new flag requires shared mind, unified agency, and image cognition, and is
restricted to a synthetic grant. Existing false/default grant fingerprint and
transport serialization are preserved. It does not authorize any production
configuration.

The native compile path checks whether an image carrier already serialized the
same signed board row, exact body hash and source ancestry. An identical shared
wire body is suppressed only in that case. It records its authorization proof in
a distinct top-level manifest collection, not in the presentation `included`
array. Packet.validate verifies exact carrier content and rejects malformed or
forged proofs. Gateway.valid rechecks the original shared-source guard on both
actual shared presentations and authorization-only proofs; stale workset or
board membership still invalidates a result. If the image cannot be presented,
the original shared body is retained. Warm increment codec removes missing
tables rather than carrying stale content; provider scope includes policy
fingerprint. Actual supplier cache behavior is not measured.

## Reproduce on a throwaway checkout

```sh
git apply --check contrib/pisces-h01/experiments/h03_attention/native_shared_wire_candidate.patch
git apply contrib/pisces-h01/experiments/h03_attention/native_shared_wire_candidate.patch
cd contrib/pisces-h01/experiments/h03_attention
python -m pytest -q test_formal_dedup_candidate.py
```

This patch includes the opt-in formal path and the test, without monkeypatching
Compiler itself. The fixture still uses a synthetic candidate producer and
offline providers; it includes baseline, exact alias, stale board, no image
capacity, Flash-compatible adapter, malformed proof and legacy fingerprint /
wire checks. Provider calls receive synthetic input only. The patch is a
candidate for independent review, not an assertion of operational readiness.

The native grant serialization helper omits the new default-false field
at the audited runtime transmission paths. Any other tools that serialize a
Grant directly must use the compatibility helper to retain older readers.
No automatic migration, deployment or real provider call is included.
