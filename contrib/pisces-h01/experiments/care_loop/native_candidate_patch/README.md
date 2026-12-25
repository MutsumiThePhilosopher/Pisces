# Native C03 typed care candidate: recovery, synthetic-only HOLD

Cloud replacement lost the frozen original diff. This new reconstruction is not
byte-identical. Prior actual isolated test 12/12 PASS (38.117 seconds) is
historical only; fresh regression results are separate. Original exact base
3ec8497a52c09b352f122e67949d5ef7a7fe7b59, formal base unchanged. Recovered patch
applied solely in sibling source copy, not deployed, no external API/user records.

- Default-off explicit Gateway care_reviews callback allowed only informed_test,
  synthetic owner, Workspace + common_attention + non-external fake models;
  no paired/managed image/common_projection/research inbox. This is host fixture
  permission, not durable signed production authorization.
- Dedicated typed common_care_concern producer validates review thread, subject,
  scope, exact currently signed final-covered observation refs and hash, typed
  payload, expiry and bounded priority. Native shared pool, actual signed board
  and existing frame are used. Generic coverage_gap stays unchanged.
- Existing Workspace.alive + source_current + eligible recheck current source
  and review permission at read and native Gateway.valid including pending
  effect authorization; existing RETRACTIONS dependency also participates.
  Care candidates do not grant operation permissions and do not masquerade as
  prediction errors. Unrelated thread cannot consume. No separate state store,
  scheduler, or daemon.
- Positive mechanism test authentic synthetic Journal -> C01 -> C03 -> actual
  typed native nomination; host invalid thread/subject/scope/hash/source denied;
  same-domain second fake provider cannot see care card; explicit review removal
  invalidates row before refresh; actual signed deletion in pending fake provider
  callback makes Workspace.alive and Gateway.valid false, result not usable,
  zero action records. Native signed Journal replay checksums match. Original
  negative generic gap test remains preserved.
- HOLD: lacks durable signed review grants and genuine production owner/subject
  authorization, cold restart authority recovery, common_projection/paired,
  cross-process atomicity, source edit before commit fence, adversarial callback
  resource isolation, actual C04 effects or real user benefit. Candidate not
  authorized for real operations. Partial mechanism result only.

Only apply patch in an isolated source copy (repository-root bin/tools required):
  cd fresh-copy/contrib/pisces-h01
  patch --dry-run -p1 < candidate.patch
  patch -p1 < candidate.patch
  PYTHONPATH=.:tests PYTHONDONTWRITEBYTECODE=1 python -m unittest experiments.care_loop.test_native_workspace_candidate experiments.care_loop.test_native_workspace_path test_common_board_native test_cognition_attention test_image_world_feedback -v

Historical original errors preserved in notes: initial copied root lacked native
identity CLI; later function name shadowed existing Workspace current board local.
Corrected both before original freeze. New reconstruction avoids both.

Recovered candidate full test run: **12/12 PASS, 39.322 seconds**
(candidate positive 1 + original negative repro 1 + native common board 4 +
native attention 4 + native world feedback 2).
Recovered negative on unmodified base: 1/1 PASS, 6.162s.
New patch SHA256 f98d24ed6dd637c671be58814fbe79e69df53f8b60841697bb83cf20911689c2.
