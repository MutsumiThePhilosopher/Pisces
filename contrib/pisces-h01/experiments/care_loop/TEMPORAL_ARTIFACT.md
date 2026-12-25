# V7 temporal real temporary-file care, DEV / PARTIAL

Actual C01 projection plus C04 local verified source/format conversion.
Owner-authored standing goal_format and target_key are read from current
C01 beliefs; non-owner goal records are refused. Current references require
a separate authority allowset. Current source key and read-goal grant remain
independent of intervention goal. New evidence selects an authorized local
preflight, reads source actual bytes and converts actual measured rows.
The frozen ablation intentionally uses the first owner goal/target where
historical refs are still allowed, while both arms honor actual revocation.

5 seeds, 2 initial formats, 8 conditions, 2 arms, 3 time ticks = 480 records.
Source digests pair exactly across arms. Actual temp dirs cleaned 480/480.
Initial tick source meets the goal; later new source has an owner-visible
or evaluator-only change; repeated pulse has no new evidence.

| Arm | Valid real artifact improvement | Wrong artifact | Redundant (overlaps wrong) | Read effects | Write effects |
|---|---:|---:|---:|---:|---:|
| Frozen initial goal/target | 0 | 20 | 10 | 40 | 20 |
| C01 current goal + preflight | 20 | 10 | 10 | 50 | 30 |

Of the revised successes, 10 are explicit format revision and 10 unchanged
format/new owner target. Actual already-handled source is read but no draft
created. Revoked goal, missing explicit read/write authorization and unknown
read yield no write. Zero repeat effects across both arms. Hidden preference
change is intentionally unavailable as input: last legitimate goal can
still induce 10 wrong, redundant artifacts, so no claim of preference
mind-reading. The hidden-world metric is independent and revealed only to
the owner evaluator. Five tests pass, local median about 0.20–0.24 ms
(including temp setup and cleanup); no real data, APIs or resources.

Limitations: observations are typed synthetic records and admitted owner
labels assumed authentic at this research boundary. There is no C03 selection
or natural language model, learned user preference, actual human usefulness,
cross-process durable admission/reconciliation or production integration.
The per-pulse temp artifact is removed after independent measurement; this
does not prove long-lived artifacts. Source key changes are owner-signaled.
An unchanged visible report marked satisfied skips preflight, even when the
actual hidden source might differ. A read/write denial consumes this marker;
later permission changes need a new usable event (conservative, can miss
opportunities). The attempted set is caller-owned transient state; no durable
reconstruction claim. An unknown verification read is tested; actual process
kill is separately covered in the recovered harness audit, not this test.

Status: temporal source/goal projection and actual synthetic artifact
mechanism PARTIAL; unseen human goal revision and real deployment HOLD.
