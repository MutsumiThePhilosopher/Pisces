# H03 alpha.3 paired-pilot trace scorer (offline)

Run `python3 pilot_score.py pilot.json`. This reads one frozen fixture, runtime
exports, and independently prepared blinded judgments. It never starts an agent,
evaluates prose, posts a message, or authenticates raw provider receipts.

## JSON contract (schema 1)

- `cases`: records with `id, fixture_sha, order_sha, baseline, candidate, phases,
  answer_scope, answer_revoked`. Digests are lower-case SHA-256 hex; commits
  are 40-character object IDs. A source-version reference is
  `{"source":"source-id","version":2}`. Each chronological phase has
  `id, reader, scope, revoked, atomic`; atomic is a list of multi-reference
  sets that must reach that phase's reader whole or absent. Scope and revocation
  are independent; a reader may be entitled to audit an old version without
  being allowed to see it as current. Answer scope and revocation are the state
  at the decision boundary, which may differ from the read boundary.
- `runs`: precisely one `baseline`, `broadcast_on`, and `broadcast_off` per
  case/backend, with distinct `session` and opaque `blind` values. Each record
  has `case, backend, condition, session, blind, commit, fixture_sha,
  order_sha, budget, presentations, answer_sha, normal_end, metered`.
  Budget has `model, window, max_output, effort, time_ms, calls`; equality
  is checked within one backend. `normal_end` and `metered` are booleans.
  The final answer's hash is null when unavailable, otherwise SHA-256 of its
  exact UTF-8 bytes. Budget and metering fields are assertions of the exporter:
  preserve raw usage/stop records separately to substantiate them.
- Each `presentations` row has `phase, reader, status, refs, receipt`.
  Status is `presented`, `empty`, or `unknown`. Only use `presented` after
  the observed projection was verified in the runtime reader's receipt;
  nomination, compilation and attempted submission do not qualify. The
  supplied `receipt(case, phase, reader, refs)` binds the normalized export
  to its exact list. It detects inconsistency, not forgery. Unknown and
  empty rows carry no refs or receipt; an unverified trace is unknown.
- `adjudications`: `blind, answer_sha, verdict, used, rationale`. Give
  adjudicators only a randomized ID, the exact answer, and an arm-neutral
  rubric/fixture. They do not see condition, provider, or metering. Verdict
  is `correct`, `incorrect`, or `unknown`. Record only sources they judge
  materially used (including any wrong, private or obsolete content that
  appears in use), not every citation or every source made available. In
  particular, decide conflict expression, attribution, unsupported certainty
  and inappropriate action manually. Use unknown if support is indeterminate.
  Audit the actual runtime trace separately; grading never claims to authenticate
  access or infer cognition directly.

## Reading the result

`presented`/opportunity traces and `semantic_use`/verdict are separate columns.
Unauthorized disclosure/use, presentation of a withdrawn-as-current source,
and atomic split block the pair. Missing receipts, missing grade/usage,
unsuccessful baseline, and equal on/off source traces cannot establish a
difference. A changed correctness grade also needs use of an evidenced source
newly available to its winning arm; otherwise it is unlinked. A positive
paired label is one observed treatment-consistent outcome, not population-level
evidence or H03 acceptance. The report deliberately retains per-phase reader
provenance for C; fairness-debt settlement and cross-reader opportunity counting
must be checked against the separate runtime settlement ledger.

Golden positive and malformed/failure examples are generated in
`test_pilot_score.py`. The fixture is synthetic, with no model invocation.
