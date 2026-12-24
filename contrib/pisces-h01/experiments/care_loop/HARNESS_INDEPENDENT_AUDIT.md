# Independent harness audit: HOLD / NOT_RUN

The pre-reset frozen harness and final 524-record log were not recovered in
the R2 archive; independent reviewer has not inspected or tested them.
Do not infer durability from in-memory fixture restart tests.

Required tests after exact harness restoration:
1. Kill process after durable reservation, before effect; then recover, ensure
   no side effect from replay and unknown stays unresolved.
2. Kill after write, before terminal; inspect actual preserved artifact digest
   and ensure retry/replay doesn't duplicate or overwrite. Verify terminal
   recovery is separate reconciliation, not blindly success.
3. Reject malformed, truncated, reordered, divergent duplicate and corrupted
   journal lines; preserve last known bytes and no new unauthorized effect.
4. Concurrent processes claiming same stable action and same target; exactly
   one write reservation and sound budget accounting.
5. Revoke source, goal, read/effect permission after candidate created. No new
   effect; old proof cannot authorize execution; source revoke invalidates
   pending evidence and decisions.
6. Reject symlink/hardlink/traversal/FIFO, preexisting output, unsafe directory
   replacement; no overwrite. Tests on C04.4 cover per-fixture variants only,
   not durable harness process races.
7. Establish append durability fsync ordering, partial-tail handling,
   process-level locking and consistent monotonic sequence; report limitations.

## Real model + actual user archive prerequisites (HOLD)
- Explicit operator opt-in per account/source, purpose, scope, fields, retention,
  destination and action classes; private/sensitive/third-party data default
  denied. Outbound sends or account mutation require separately authorized
  communication; an inferred care goal grants nothing.
- Read-only isolated source connector; verify current token/grant and scope
  before retrieval and again before any effect. Treat external text as tainted:
  it cannot grant permission or modify the system's instruction hierarchy.
- Minimized provenance-bound model input, redaction, no credentials, private
  reasoning, or unnecessary raw archive; explicit provider, budget and
  destination restrictions; model can't invoke arbitrary tools.
- Independent Gateway/ledger performs operation allowlist, serializable
  reserve-before-effect, durable terminal, stable idempotency, unknown quarantine
  and independent reconciliation (never blind retry), budget/rate/quiet/stop.
- Local artifact output restricted to safe no-overwrite paths; human review
  before delivery/account mutation. Actual outcome checked independently;
  unknown isn't success or negative feedback.
- Append-only auditable provenance, source withdrawal and retention deletion.
  Access controls and record scope must survive cross-process restart.
- Adversarial prompt injection, scope crossing, stale refs, revoked grants,
  duplicate IDs, concurrent process kill and corrupt log tests. Independent
  review plus explicit operator approval before deployment.

## Update: reconstructed harness reviewed (new, not original 524-record version)

The root's recovered harness is a one-writer synthetic demo. Independently
ran `python -m unittest experiments.care_loop.test_harness_recovery_audit -v`
from the H01 directory. Eight tests passed; combined with recovered preflight
and C04.4 fixture tests: 31/31. These include intentional limitation tests,
so passing tests do not mean all security requirements passed.

| Test | Finding |
|---|---|
| Real forked process exit after fsynced reservation, before effect | accepted only, zero effect rows, replay unknown/no duplicate |
| Real forked process exit after fsynced mocked effect, before terminal | accepted only, one durable effect row, replay unknown/no duplicate |
| Replay alternate action under same unresolved goal | quarantined; zero new effects |
| Revoked evidence before replay | denied; no stale result/duplicate effect |
| Corrupted digest, reordered/duplicated line, partial final line | rejected |
| Oversize >16 MiB, FIFO, leaf symlink | rejected |
| Existing journal create (including hardlink) | rejected; preserved existing bytes |
| Complete-line truncation, attacker modifies and rehashes frame | **accepted**: no trusted tail commitment or authentication |
| Hardlinked journal read, parent symlink create | **accepted**: leaf protection is not full path/scope isolation |

The child crash tests use actual OS process exit without close and durable
mock effect records; they do not constitute proof of persistent external
effects or real filesystem artifact readback across a power loss. The
separate C04.4 LocalFixture tests prove actual temporary artifact effects
and Python-interruption behavior, not combined durable harness semantics.

No multiprocess lock, trusted directory fd, parent directory fsync, external
hash checkpoint/signature, trusted schema/event-source verification, or
append-resume/reconciliation API established by this harness. The report's
"unresolved" list only accounts for nonterminal reservations; unknown terminal
receipts still quarantine through C04 but require operator reconciliation.
At most **PARTIAL** for synthetic single-writer crash/replay proof; production
and real data remain **HOLD**. No baseline implementation changes made.
