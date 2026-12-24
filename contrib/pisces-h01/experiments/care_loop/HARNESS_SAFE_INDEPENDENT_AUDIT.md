# Optional SafeJournal independent audit: PARTIAL/HOLD

The optional reconstructed harness_safe.py is separate from the earlier frozen
one-writer harness. Independently ran 6 new tests plus root's 4 existing tests,
10/10 passing (including intentionally reproduced limitations).

| Actual executed test | Result |
|---|---|
| Complete-frame tail removed, trusted external copied checkpoint retained | reject |
| Entire chain rehashed after editing data, original externally copied checkpoint retained | reject |
| Same edited chain without checkpoint | accepted, explicit unauthenticated inspection mode |
| Concurrent separate Python process attempts resume while parent flock held | blocked; succeeds once parent closes |
| Root directory renamed and replacement root created | old dirfd pinned, new path contents untouched |
| Pinned journal leaf renamed/replaced during open | rejected before new write |
| Parent symlink opens | rejected |
| Actual forked process abrupt exit after accepted + durable logged mock effect, checkpoint received by parent via pipe | resume with exact checkpoint, accepted-only unresolved; replay unknown; no repeat effect/new journal record |
| Mutate exposed in-memory row | succeeds without checkpoint changing |
| Append malformed typed action, then mint checkpoint | succeeds at append; reopening fails typed decode |

The crash case proves a real process exit and exact external checkpoint plus
actual fsynced synthetic journal receipts; it does not prove external action
durability or physical power-loss ordering. The parent checkpoint is received
in memory via pipe, not a separate durable authenticated authority.

## Specific remaining fixes
- Keep the mutable row data private; provide immutable or detached snapshots.
  Validate/recompute the checkpoint against the canonical frames before
  returning a trusted semantic checkpoint. The current public mutable rows
  field permits in-process semantic-view forgery not reflected in its digest.
- Validate typed event/source/scope, limits, action transition and effect
  consistency on append before persisting and before issuing checkpoint.
  Current typed action validation is delayed until read/resume, so a caller
  may poison the durable log with an invalid event. Base frame validation
  only checks shape; strict integer types and bounded scope/schema required.
- External trust needs independently durable, monotonic checkpoint commitment;
  failure between journal fsync and checkpoint commit needs explicit
  quarantine/reconciliation, not automatic acceptance of untrusted tail.
- A pathname can be replaced after root open; pinned-dirfd writes remain
  directed to the original directory, but the operator may lose the old path.
  Revalidate location or maintain a trusted root identity when necessary.
  flock is advisory; same-UID hostile host can bypass advisory lock, alter
  code/log/checkpoint. No adversarial trusted-host claim.
- Durable receipts are not external-effect proof. Preserve independent
  reconciliation; no blind retry on unknown, no production authorization,
  no current real user data/provider use.

No modified frozen source. Formal system remains HOLD; this is optional
trusted-host synthetic one-writer storage mechanism evidence only.
