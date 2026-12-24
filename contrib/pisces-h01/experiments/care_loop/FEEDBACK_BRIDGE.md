# C04 → C02 feedback bridge (isolated research)

C04 terminal status is an execution fact, not a user's benefit judgment.
This module projects learning inputs from the existing admitted fixture
action journal with separate context and benefit receipts. No additional
journal, current authority, model callback, external action or source lookup.
Existing C02 utility and C04 learned operation selectors are unchanged.

## Contracts and boundaries

- `action_record_ref(ActionEvent)` is a deterministic content-bound selector
  for one existing accepted/terminal record, not a new signature. Native action
  events lack independent event IDs in this fixture. The caller admits these
  selectors only for actual trusted owner/journal records. The module uses
  unchanged C04 `_journal_state` to check reservation/terminal linkage,
  terminal uniqueness, scope/goal/operation/signature/target/refs and chronology.
- `BeforeActionContext(ref,action_id,scope,goal,operation,signature,captured_at,
  context,evidence_refs)` is separate admitted context proof captured
  strictly before accepted time; nonempty normalized context, evidence refs
  subset of the actually accepted action's causal refs. Exact context is opaque
  and not semantically inferred here. Multiple conflicting context versions
  cannot produce a benefit label.
- `BenefitReceipt(ref,action_id,scope,goal,operation,signature,observed_at,
  source,outcome,evidence_refs,verified,valid_until)` comes from explicitly
  observed user benefit/refusal or an independent objective benefit validation
  (not merely successful execution). It must be verified and prior to the
  next selection, strictly after terminal time, and bound to the same accepted
  action. Independent evidence refs must be separately allowed and distinct
  from execution records, before-context supports or other feedback identities.
  Source labels such as `user` and `independent_outcome` are typed host
  admission assumptions, NOT authentication or real-world truth proof.

`project_feedback(journal, contexts, benefit_receipts, scope=..., now=...,
allowed_refs=...,max_age=30)` returns a disposable `FeedbackProjection`
containing original `ActionFeedback` for operation selection, original
`Feedback` for C02 utility, explicit scope-bound `declined_goals`, per-vote
dependency refs and rejected reason pairs. A source receipt ref is carried
through both views; this is one experience represented for two distinct
learning purposes, not two observations. No `Episode.outcome` world-obstacle
record is emitted. Before context and benefit response are not external input
for action authority.

Action succeeded alone => no vote. Failed terminal is not negative
benefit; accepted-without-terminal or unknown action is not learnable without
separate verified refusal. A separately observed explicit unknown/no response
yields None, never False. Ordinary observations age out; positive and negative
contradictory outcomes for the same action fail closed. One action gets one
observed vote, even if multiple separate confirmations repeat it. Duplicate
source refs are idempotent; divergent duplicate identities or cross-role
reuse fail closed. Scope-filtered malformed journal or record types return
empty projection; invalid bindings or expired or withdrawn support never vote.

Explicit terminal C04 `declined` (actual verified synthetic user refusal),
or a separately admitted verified direct user refusal, produces an independent
goal veto. It is not averaged as a negative reward, not expired by max_age, and
does not disclose before-action context merely to enforce a rejection. An
admitted direct user refusal can still veto with ordinary context proof
withdrawn. Keep original owner permission/decline controls independently:
withdrawing access to any refusal record does not grant permission for future
action, and a content hash cannot reauthorize. Actual authorization renewal
not modeled.

The projection must be freshly rebuilt against the current admitted view **at
every downstream selection**; do not persist derived rows detached from their
dependencies. It verifies entire accepted support, before-context proof, action
receipt and separate benefit proof before producing a vote. If an upstream ref
is revoked, recompute; no stale positive carried forward. Existing selectors
check source-row refs; the host must also bind dependency refs into the
current concern/candidate evidence before a real integration. No cross-process
atomic source admission, externally authenticated receipts, privacy deletion,
or actual human observational feedback verified here.

## Actual fixture tests

8/8 tests pass. A combined unchanged C04 action-choice/pilot/stability-gate
regression run passes 39/39. No API or GPU; synthetic fixtures only.

The tests execute six actual C04 fixture actions with independent tool
readback: three draft preparations and three info checks, all terminal
succeeded. Without independent benefit records, neither utility nor action
selector receives a label and the learned selector waits. Separate synthetic
owner observations report drafts useful and info checks not useful. This
projects six bounded utility/action feedback rows, selects the draft operation
through the actual C04 selector (not cheapest), and supports positive C02
utility when only the favorable observed history is admitted; mixed utility
appropriately abstains. Revoking any one positive benefit, its independent
evidence, before-action context/proof, or accepted/terminal proof drops support
below the existing action selector threshold and it waits. The tests also
exercise future/stale/unverified input, independent outcome source, wrong
binding or reused tool-success ref, duplicate/conflicting feedback, malformed
action journal, absent terminal, unknown benefit and explicit refusal.
This is a plumbing/provenance diagnostic with fixture-generated owner reports;
not real-world benefit learning or online exploration evidence.

Reproduce from `contrib/pisces-h01`:

```sh
PYTHONDONTWRITEBYTECODE=1 python -m unittest -v experiments.care_loop.test_feedback_bridge
PYTHONDONTWRITEBYTECODE=1 python -m unittest -q experiments.care_loop.test_feedback_bridge experiments.care_loop.test_stability_gate experiments.care_loop.test_action_choice experiments.care_loop.test_pilot
```
