# Native candidates after 59e782f5

These are independently reviewable unified diffs against the clean pinned
`59e782f5fc6759d1b3fd913a6de1b5e16cb93b75` checkout. Each passed
`git apply --check` on that exact revision. Apply one at a time in separate
throwaway trees. They are not applied to runtime on this branch and are
not production authorizations. In particular, several patches touch the
same constructor or cognition loop and must be composed and retested
before a unified candidate is considered available.

- `native_common_runtime_candidate.patch`: constructor-only synthetic opt-in,
  native Gateway and CognitiveLoop use a signed shared election built from
  native Inbox, continuation worksets and Workspace projections; checks
  dispatch/effect and receipt under the native Journal. Legacy, empty
  projections, responder, background and relay preserve the original path.
  The implementing worker's pinned run passed 12 tests, not actual inference.
- `native_quiet_listener_candidate.patch`: five synthetic tests for keeping
  local projection awake when there are no tasks while preserving authorization.
- `native_rest_recovery_candidate.patch`: one two-process test on settled
  rest recovery, no replay of a completed read; does not resolve remote
  request uncertainty after an abnormal crash.
- `native_beta1_candidate.patch`: four offline tests for a bounded paged
  archive entry and source-bound selective consolidation. The semantic
  encoder and sandbox action receipt are labeled fixtures. The bound counts
  returned pages/rows; underlying raw event scanning remains a gap.
  Some independent experiment file names overlap this branch; apply on the
  pinned base, not blindly over a later tree.
- `beta3_compute_evidence_candidate.patch`: five offline tests including
  old routing controls; real packet meter and trusted fixture capability/rate
  evidence yield different fresh-session routes under matching quotas and
  required reserve; owner pins and scope remain. This is experimental code,
  not evidence of real provider quality, prices or migration.

The known native typed-read serialization blocker is documented and reproduced
in `test_native_read_park.py`. Rest/listener and common/recall patches do not
resolve that blocker by themselves. A shared production mechanism needs a
reviewed digest, compatible default policy, all original scope protections,
a complete offline run on a host that supports required namespaces, and
approved real two-provider acceptance. None of these patches grants that.
