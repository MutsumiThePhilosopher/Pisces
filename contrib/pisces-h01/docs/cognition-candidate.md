# H01 cognition candidate P0

Base: `9803ba2b48d782dc8e24b2be7653f30b94901a8b` (pisces/h01-dual).
This is an isolated review candidate. Do not install directly into the running
identity. No write to existing identity data or provider/Slack call is required.

## What changed

- The existing settled-activity path labels each row with its observation
  reference, whether underlying work was active, and whether an actual excerpt
  is available. An observation is not proof of task completion. The paired
  response gates, domain checks, and source verification remain in effect.
- `continuity experience` optionally searches prior signed revisions by cue:
  see [Cue recall](cue-recall.md). Old clients and unfiltered paging still work.
  Matching is lexical. It does not autonomously create impressions or embed history.
- DeepSeek and Codex App Server receipts distinguish measured local
  bytes from nominal configuration tokens. The Codex diagnostic measures system
  plus submitted text before RPC framing; for a resumed thread it does not
  include provider-owned past history. The DeepSeek diagnostic reports the
  actual serialized request, and reports a pre-dispatch cold rollover separately.
  Neither is an estimate of the provider's effective full prompt token count.
  The existing signed byte ceilings and authority checks are unchanged.
- The offline coalition shadow function consumes the authorized `ranked`
  projection of an existing workspace event, using exact shared references.
  It proposes IDs only. Production ranking and broadcasting are unchanged.

## Review and rollback

Review in a clean worktree and apply only on the pinned base; if the deployment
base differs, inspect the diff and replay rather than applying it directly.
No dependency, migration, extra worker, or service is required. To revert a
trial, return to the original revision and preserve the existing identity log.
No sent item should be replayed merely to reconstruct history.

From `contrib/pisces-h01`:

```sh
PYTHONPATH=tests python3 -B tests/reap.py python3 -B -m unittest -v \
  test_activity_coverage test_context_budget_p0 test_signed_cue_recall \
  test_shadow_coalition test_shared_evidence_acceptance test_app_session
```

Before a rollout, run the full native suite on the target Ubuntu environment,
including `test_recent_activity`, `test_native_feedback`, and `test_latest_reading`.
In a separate authorized trial measure both actual provider routes on the real
configuration. Do not interpret the existing private Flash profile's 65,536-byte
requirement or the separate renderer ceiling as a 512K acceptance proof. This
candidate does not expand those signed limits, reorganize the cached prefix,
author a reply on behalf of another process, or turn on semantic-memory or
coalition-based runtime selection.
