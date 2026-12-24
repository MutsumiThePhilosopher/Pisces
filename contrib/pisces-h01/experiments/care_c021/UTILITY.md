# C02.1: utility and uncertainty gate

## Goal and non-claims

C-P0 exposed a sharp distinction: knowing what is unresolved does not establish
that an inquiry or intervention will help. Here C02.1 adds a disposable,
proposal-only utility filter to the new isolated care_c021 experiment; the
previous care_cp0 files and runtime remain untouched. This is a bounded explicit
feedback baseline, not independently discovered semantic preferences, a new
motivation/attention scheduler, a reward model, or a demonstrated real-world
care policy.

Interfaces:

- `Feedback(ref,scope,goal,context,beneficial,declined=False)`: an earlier,
  observed (or unknown) feedback receipt; context is the full visible factual
  situation at that time; benefit None means unverified, not failure.
- `train_feedback(feedback)`: deterministic disposable view from already
  admitted feedback, exact ref deduplication, divergent duplicate ref failure.
- `assess(Case,Finding,model,mode="context",min_support=2,allowed_refs=None)`: returns
  `Decision(action,confidence,refs,reason)`, with `observe` = inspect already
  authorized evidence/abstain from asking, `wait` = take no external action,
  and `ask_candidate` = proposal only, still requires independent consent and
  action-policy review.

C02.1 receives an independently constructed finding from the upstream evidence
mechanism. Even obstacle findings cannot create facts or disclose new evidence.
Legacy current-only findings must cite nonempty refs that are a subset of
Case refs. For a real relational Finding citing prior episode support, the
trusted caller supplies an explicit fresh `allowed_refs` set (scope and
provenance already authenticated upstream). All Case refs and Finding refs
must be admitted, and Finding must intersect current Case refs. Historical
refs are never relabeled as current. Prior feedback is independently filtered
to admitted refs when this set is present. Missing current evidence or revoked
historical support yields wait; missing feedback can lower support below the
gate. Explicit admitted declines continue to veto across contexts. The module
cannot trust or authenticate a stale/forged allowset; this is a caller boundary.

## Fixed conservative gates (before benchmark)

Both contexts and goals are opaque strings and exact normalized facts; no life
domains, evaluator scenario names, hidden labels, or hard-coded semantics. A
finding of clear -> wait; uncertain obstacle -> observe, no explicit goal ->
wait. Neither absence of conversation nor an interesting knowledge gap is an
authorization or sufficient reason to intervene.

All explicit prior refusals for this scope+goal veto both modes across contexts;
a later favorable outcome cannot overwhelm the refusal numerically. This is a
deliberately broad conservative scope for P0. A later explicit permission
renewal is not represented here. In production the owner permission state
must remain independent, including any active prohibition after feedback view
redaction; no inferred reauthorization.

Context variant uses exact normalized context of prior same-scope, same-goal
feedback. Goal-mean variant uses only same-scope, same-goal prior feedback.
Both have identical preregistered hard eligibility and sample policy:
at least two actual outcomes, at least half of applicable feedback verified,
and unanimity of known outcomes. All favorable -> ask_candidate, all negative
-> wait, mixed or sparse -> observe. Unknown feedback never enters the success
or failure count; it diminishes evidence strength. The score proxy is
min(upstream obstacle score, observed_count/(applicable_count+2)); no
probabilistic calibration, no confidence=1 assigned to predictions. Identical
histories get identical decisions even if hidden worlds differ. An unobserved
current outcome requires explicit uncertainty even when all history was positive.

The context-specific variant is a conservative association lookup; it does not
invent a feature selection rule, infer similarity, generalize to unseen
combinations, or estimate causal benefit. The stronger goal-mean ablation
may cover cases that exact matching abstains from. A real future learning study
needs independent feedback collection, intervention-choice confounding checks,
held-out contexts and calibration; none is supplied by table lookup.

## Relation to existing modules

C-P0 C02 already uses the native `cognition_motivation.information_gain` and
`nominate` mechanisms for conflict-oriented inquiry nomination. Information gain
is not equivalent to benefit; this separate utility gate does not call
`nominate` just to produce a utility score and does not alter H02/H03 budget,
attention, scheduling, Journal, or action policy. A future approved native
integration would place the gate between grounded candidate and existing
workspace/policy, with the current verified source/permission checks preserved.

The experiment has no I/O, provider, network, API, scheduler, outgoing messages,
or independent fact store. Scope admission, temporal cutoff of strictly earlier
feedback, and source/ref revocation are upstream invariants; rebuilding from
currently authorized receipts filters revoked rows, but proves no physical
deletion of their originals. Feedback ref identity is a test fixture here, not
a signed real Journal verification.

## Verification

From `contrib/pisces-h01`:

```sh
PYTHONDONTWRITEBYTECODE=1 python -m unittest -v experiments.care_c021.test_utility
```

11/11 tests pass (local CPU, no external resources): same goal+issue differing
observed contexts, pooled mean ablation, identical visible history, explicit
uncertainty, scoped broad refusal, actual evidence view filtering, unknown
outcomes, absent goal/uncertain/clear finding handling, invalid evidence,
idempotent normalized receipts, swapped-history causal diagnostic, and actual
relational.predict integration with distinct historical/current refs, fresh
allowset, historical/current/feedback withdrawal, entirely historical ref
rejection, and admitted refusal.

These tests establish the local gating mechanics only. Matched CareBench
evaluation and evidence of helpful behavior are separate and must keep the
evaluator and future labels out of the learner. No actual private data or
real-world user feedback has been used.
