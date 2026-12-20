# H01 P1: scoped recall, context continuity, and workspace selection

The patch series is based on the public dual branch
`9803ba2b48d782dc8e24b2be7653f30b94901a8b`. Apply both commits to a clean
review worktree. Do not run against an existing Pisces identity during review.
The P0 and P1 patches upgrade implemented behavior; there is no migration of
the original trajectory and no new model, daemon, store, or provider credential.

## Paths and behavior

- **Recall:** signed history supports an optional lexical association query and
  explicit impression records. Complete, authorized, newly read evidence can
  support or challenge a revised impression. Old notes stay intact. Existing
  unfiltered callers still work. See [cue recall](cue-recall.md).
- **Working context and dialogue:** paired-reply activity can put a matching
  earlier settled observation ahead of unrelated recent work; scope and source
  checks precede ranking. In-flight, unpresented, and unverified actions do not
  turn into settled evidence. The two API adapters now share the exact native
  cursor: matched prefixes do not get sent again, append-only merged user
  messages send only the tail, and cold boundaries get current classified
  material. Native history remains canonical; no provider-specific reasoning
  is transferred between providers.
- **Attention and global workspace:** signed Scheduling's `coalition_rank`
  defaults to false (old grant fingerprints unchanged). When enabled, one
  shared source in the same visibility scope receives one bounded preference
  for two kinds of eligible evidence, regardless of aliases. Existing age,
  expiry, resource allocation, filtering and finite broadcast still apply.
  Current impressions can compete for actual broadcast. A revision hides
  the old row and invalidates its readset. No change to transport permissions.
- **Wide input and limits:** a distinct signed synthetic-only
  `synthetic.wide.1` fixture keeps large exact text through bin/context and
  the actual compiler/gateway up to a 768 KiB wire budget. The changed
  Shellm renderer is pinned by exact checksum and its size override is
  cleared for existing grants. External adapters and mirrors are refused
  for the synthetic wide route. Private signed byte ceilings, request budget
  logic, and service frame caps remain intact. Local bytes are never a claim
  about effective tokens or what a real provider actually consumed.

## Review in a clean worktree

```sh
cd contrib/pisces-h01
PYTHONPATH=tests python3 -B tests/reap.py python3 -B -m unittest -v \
  test_activity_coverage test_context_budget_p0 test_native_history_cursor \
  test_wide_context_local test_scoped_activity_ranking test_coalition_runtime \
  test_shadow_coalition test_signed_cue_recall test_impression \
  test_shared_evidence_acceptance test_counterevidence_replay test_app_session
```

Test with `H01_STRICT_NATIVE=1` on target Ubuntu, then run the full native suite
and compare the original pinned base on the same host. Treat any remaining
failure in worker startup, incomplete or mismatched delivery, stale readset,
budget accounting, or isolation as a rollout blocker. Keep the isolation and
delivery checks enabled. Do not sign a larger production grant or deploy under
the synthetic policy. With separate authorization, run a bounded live trial
with a new known test identity: verify actual total/input/output token
accounting and effective context with both providers, prefix cache counters,
resumption after a DM, and serialized delivery receipts. Preserve authorities,
timestamps, and the before/after matched comparison in the trial evidence.

To roll back, disable the new signed scheduling option on the next authorized
window or return to the original code in a fresh worktree; keep the live log.
The old release does not parse records with the new impression field. If a
target trial wrote new impressions, restore a separate pre-upgrade snapshot
rather than starting older code on that evolved identity. Never replay sends
as part of rollback.

The candidate still keeps Responder as the first reply author and Monolith as
the follow-up author. It does not add active memory consolidation, semantic
embeddings, or certify provider-visible 512K or real-model behavioral gains.
