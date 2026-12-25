# Explicit goal-outcome settlement seam (isolated C-series)

Previous temporal DEV result is retained unchanged: extra goal_status input
changed a learned schema, so suppression did not establish understanding of
completion. This narrow adapter tests a different mechanism, not a repair to
or replacement for those raw results.

## Contract

GoalReceipt(ref, at, scope, subject, goal, source, outcome, verified,
evidence_refs, opportunity=None). The independent host is responsible for
admitting a distinct receipt ref from actual owner report or independently
verified mock outcome; the model cannot create receipt authorization. The
current allowed set must also include receipt ref plus evidence_refs. Only
owner may refuse/reopen. Receipt is bound to an existing exact subject/scope/
goal, not arbitrary text or a field name. Invalid/foreign/future/new-goal
records do not become completion. Duplicate identical receipts are idempotent;
conflicting ref or simultaneous settlement is rejected.

project(events, receipts, scope=..., now=..., admitted_receipts=...,
allowed_refs=...) returns concerns, statuses, withheld IDs; status unknown is
not completion. Missing receipt retains ordinary C03 behavior. Latest admitted
unavailable/unverified/unknown receipt does not revive an earlier completion.
For a potentially completed goal, hold action pending new current evidence,
not fabricate resolved. Explicit owner receipt refusal remains a durable
C03 reject even if source is later unreadable; only distinct actual native C03
owner authorize plus fresh owner reopen and current novel supporting refs can
resume it. Reopen does not itself grant tool rights or new goal authority.

Current completion projects a disposable C03 resolve after the newest
observed event tick. Source actual time is preserved separately on GoalStatus;
the generated C03 event is an ephemeral projection, not an authored receipt
or new timestamped fact. This prevents later generic observations from
reactivating an explicitly handled goal. Pending native attempt remains
pending; independent completion status cannot forge attempt settlement.
A stale reopened observation ignored by native replay cannot turn another
unrelated concern view into effect eligibility.

Use elect(settlement, allowed_refs=...) for the existing native attention
selector, and recompute project immediately before C04, then use
active_for_effect(settlement,id). Both exclude withheld IDs. Never reuse a
previous active Concern; C04 still validates actual independent scope, goal,
operation, budget and authority, and action ledger blocks duplicate effects.
No new persistent ledger, second fact source, scheduler, system identity or
tool capability.

## Evidence

14 new tests +33 C03 +32 C04 +4 native attention =83/83 PASS, 0.031s
(see results/goal_settlement_tests.txt). Actual native generic attention
selects open concern before closure and selects none after independent closure.
Unrelated later same-goal observation alone does not complete; explicit receipt
continues to suppress such observation. Withdrawal yields UNKNOWN and withholds
effect; explicit distinct owner reopen with new current evidence can nominate
same concern ID, older reopen cannot authorize unrelated newer evidence.
Refusal remains closed absent separate native authorize, including evidence
withdrawal and attempted reopen. Unverified, nonadmitted, cross-scope/subject/
goal, future, ambiguous, duplicate and pending cases exercised.

One C04 synthetic mock actually produces a draft; independent objective readback
matches intended result despite model-expected field being a guess. Host
admits completion only after successful readback, projected closure denies
second active effect, withdrawal UNKNOWN likewise; fixture effects=1,
action ledger records=2. No external actual action, no model or API, no
hardware changes. This tests the causal route from structured receipt to
closure and action suppression; it does not demonstrate natural-language
comprehension of completion, model-generated goals, or autonomous owner
permission extraction. Signed native production receipt binding, atomic
revalidation across processes, real-life outcome checking and formal pilot
integration remain NOT_RUN.

Reproduce from contrib/pisces-h01:
PYTHONPATH=.:tests PYTHONDONTWRITEBYTECODE=1 python -m unittest experiments.care_loop.test_goal_settlement experiments.care_loop.test_concerns experiments.care_loop.test_intervention test_cognition_attention -v
