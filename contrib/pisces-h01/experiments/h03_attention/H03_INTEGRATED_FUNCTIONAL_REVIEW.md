# Pisces H03 integrated functional candidate — offline review, not activation

## Apply target and integrity

Public stable exact base: `owl/h03-alpha.3 @2fcfd088035e396bc76fc4254f8fc07bff0f3838`, tree `7ba4d7ae846360119cf3ef58581a7186cab8a824`. Local equivalent base commit 4f8c72c has identical tree. The single unified patch `h03-integrated-functional.patch` (SHA256 4afdc85a00ae9d8f1f621d8beba7fe16332aa1392bb80b789b9792ebf96a36c9) was actually applied with `git apply --cached --check` then `git apply --cached` to a clean independent index of this tree. Expected exact result tree `b2f698895cf9ca816c3f5e676fb3190ff9a819d1`; local detached review commit 32956f920e25ff767fe5f0f4b3527f5dd8b68c9c. This local commit hash does not identify a published branch.

Review on a separate checkout from the exact public base; do not patch a running identity. Commands after obtaining the matching public base:
```sh
git worktree add --detach ../h03-review 2fcfd088035e396bc76fc4254f8fc07bff0f3838
cd ../h03-review
git rev-parse HEAD^{tree}
git apply --check /path/to/h03-integrated-functional.patch
git apply --index /path/to/h03-integrated-functional.patch
git write-tree
```
On the exact base the last command should return b2f698895cf9ca816c3f5e676fb3190ff9a819d1. If applying to a later public branch which contains normalized review artifacts, the tracked source/test base must be compared; whole-tree hash will differ by those artifacts. Never apply on top of individually applied fixes or blindly resolve conflicts. Use the one patch rather than the previous review patch sequence. This is not an instruction to modify installed grants, restart daemons or deploy.

The full local tested functional tree 34724d3 differs from 32956f9 only by two excluded standalone typed read park diagnostic/design files. Executable source and all remaining tests are identical. Changes 48 files, 1756 additions/113 deletions, largely regression tests and review docs. No speculative side child, native worker handshake, or extra lifecycle state in this integrated patch.

## Implemented scope

- Consolidated foreground admission and scoped role-stop controls, independent responder authority and real force/drain guards. Avoid two duplicated controller operations and remove two mutable authority/routing shadows; do not weaken independent egress and ledger fences.
- Newly issued zero-default mandatory inter-round rest, explicit earlier signed 300s stays in force; actual backend pacing, no-work waiting, expiry and ordinary budget remain.
- Current-source recall filters empty/ineligible metadata before ranking. Two bounded typed-candidate pages with up to 96 records each, global rerank and typed cross-page links; failure disables dense for the entire query. Current records only, not an unlimited archive index. Deterministic local encoder fixture is not semantic-transfer evidence.
- Exact duplicate shared/native card body emitted once, signed original shared claim preserved as proof-only row. Source/role/scope/readset effects remain, no invented credit or shared state. Matched actual compiler packet 5672→5482 bytes.
- Losing same-segment continuation restored until actual usable presentation, using existing signed frame deferred field and receipt transaction. An independent consumer cannot retire the first's waiting thought; no new scheduler.
- Narrow cold transport can again compete with already presented but still current world evidence; old measurements remain fenced.
- Same-text revisions with expanded causal domain labels invalidate an old current impression until explicitly reacknowledged. Same-scope metadata revisions are preserved; original public/private boundaries remain.

## Actual final cross verification

1. Full cumulative tree (identical runtime/tests as apply tree): 7/7 in 29.184s, four exact carrier tests + second consumer retention + narrow cold world + same-text source scope. Raw log `latest-cumulative.log`.
2. Independently applied detached tree: 8/8 in 25.059s: new default/legacy signed cadence policy, immediate eligible next activity, legacy explicit rest, no-work event wait, true provider interval remains, signed post-arbitration drain no launch, scoped monolith-only stop preserves independent responder, actual two-page recall with 96 nonempty current distractors and source fence. Raw `h03-integrated-scheduler-recall.log`.
3. Earlier scoped tests/old red controls are in individual archives and patch notes (overlapping test runs not a full unique suite). Prior local 3/3 continuation fairness/replay/independent-backend controls passed (23.623s). Do not present totals as full H03 acceptance.

Reproduce compact final groups from `contrib/pisces-h01/tests`:
```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=..:../experiments/h03_attention OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m unittest -v test_current_native_carrier test_continuation_retention.ContinuationRetention.test_second_consumer_does_not_retire_first_consumers_losing_continuation test_image_cold_world.ColdWorld.test_narrow_elected_confirmation_survives_cold_request test_current_impression_scope
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m unittest -v test_round_cadence.Policy test_round_cadence.Cadence.test_next_ready_activity_runs_at_same_clock_without_artificial_wait test_round_cadence.Cadence.test_explicit_legacy_rest_still_blocks_under_original_signed_value test_round_cadence.Cadence.test_no_work_waits_for_event_without_busy_loop test_round_cadence.Cadence.test_actual_provider_interval_is_not_removed test_foreground_admission_race.ForegroundAdmission.test_drain_after_signed_arbitration_is_no_launch_and_clean_close test_role_stop_admission.RoleStop.test_role_only_stop_leaves_independent_responder_authority test_recall_candidate_window.RecallCandidateWindow.test_second_nonempty_page_dense_recall_is_native_and_scope_checked
```

## Unresolved acceptance

Full native namespace preflight unavailable in this environment; native multi-process dispatcher/read-park acceptance NOT_RUN. The separate physical typed-read synthetic test and unsafe-naive-extra-lease control establish that ordinary B cognition still cannot run during A's read in safe scope. No full H03 alpha.4 local continuous clock or unique global producer election is claimed. The distinct independent consumer tests use separate elections, not a unified global winner. Authentic Terra/Flash and real cache/semantic performance, full historic archive index, opt-in compatibility worker handshake and complete native integration suite remain unverified. Existing explicit installed policies are unchanged; no production or real API calls were made. H02 and H05 experimental work are separate.

## Reproducing the review

The local copy of `h03-integrated-functional.patch` omits Git mail footers where present and normalizes blank context lines. Its SHA256 is `4afdc85a00ae9d8f1f621d8beba7fe16332aa1392bb80b789b9792ebf96a36c9`. The original in `c65fdab` has SHA256 `20df8d61c5be2a1d2fe504d8829cee74b9b54314210ea423109bdb4addfd24fc`. Both copies yielded tree `b2f698895cf9ca816c3f5e676fb3190ff9a819d1` from tree `7ba4d7ae846360119cf3ef58581a7186cab8a824` in independent Git indexes.
