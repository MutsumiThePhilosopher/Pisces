# SafeJournal post-audit fixes, isolated research / PARTIAL

Historical independent audit remains unchanged. Exact old source and old
test file (including two reproduced negative probes) archived under
results/safe_journal_pre_fix_source.py.txt and safe_journal_pre_fix_tests.py.txt.
Live suite retires the two old bug-expecting tests and adds four positive
regressions.

- Private row list, detached deep-copy tuple public snapshots, read-only
  last/size, canonical chain recomputation and action state validation before
  checkpoint issuance. Caller mutation of original input or returned nested
  snapshot cannot alter the journal's internal view/checkpoint.
- Pre-write strict frame shape/integer sequence/header, action schema/field,
  scope, reservation/terminal, unique pending receipt, operation and target
  binding against reserved effect key. Rejected invalid candidates do not
  mutate bytes, checkpoint or usable journal. A legitimate failed/partial
  write still poisons the open instance and disables checkpoint issuance.
- Typed observation/episode/feedback/concern/admission records decode and
  require matching scopes; this is schema-level, not a complete authenticated
  event-source authority or semantic validation of every historical field.
- Positive test normal mock ask→message→effect→terminal remains valid.
- 12/12 focused post-fix tests passed: 4 root, 4 independent still applicable,
  4 new regressions. Actual abrupt child process exit/resume, checkpoint
  rewrite detection, descriptor pinning and separate-process flock still pass.

Limits: accepted/effect receipts do not prove real external effect; no
hostile same-UID isolation, physical power loss, independently durable
checkpoint commit, adversarial concurrent path/root swap guarantee or real
user authorization. Trusted host and operator boundary still required.
Formal real deployment HOLD.
