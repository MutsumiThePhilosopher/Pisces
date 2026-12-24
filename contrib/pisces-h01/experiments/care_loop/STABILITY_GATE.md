# C02.4b stability gate for C03/C04 (isolated integration)

An optional host adapter that connects the validated prospective belief
lifecycle to actual care fixture execution; frozen compose/pilot/intervention
and the C02.4b implementation remain unchanged. No additional scheduler,
Journal, action permission, data source, API, network or private data.

## Inputs remain separate

- C01 current observation events, selected subject/scope/goal and an independent
  current allowset. Rebuild the projection; known unexpired stated goal only;
  all current condition facts must be within explicit max_case_age of their
  observed availability time. Missing/withdrawn/overage condition evidence
  cannot be carried through as a new opportunity. The goal may remain
  long-lived if still valid in the source projection.
- Chronological C02 world-obstacle `drift.Receipt` only. Each authorized receipt
  must precede the current case ordinal; replay using actual
  `replay_revalidated`. Detect contradictory settled observations only, not
  imagined outcomes or tool success. A state of SUSPECT or SUSPENDED cannot
  emit a proactive Opportunity. ACTIVE still requires a fitted model.
- Separate `UsefulnessReceipt(ordinal,Feedback)` for actually observed prior
  benefit; unknown remains unknown. No world labels or action receipts are
  converted into benefit.
- Separate `ActionFeedbackReceipt` for actual terminal action status. A
  successful tool action is not evidence of changing the world law or user
  benefit. Explicit action refusal conservatively vetoes; the existing C04
  authority/Journal remains an independent permission gate. Shared authorized
  receipt identities across roles fail closed. This is a typed-host fixture,
  not an authenticated production observer or automatic source conversion.
- `PhaseProof(scope,goal,phase,epoch,through,refs,basis_refs)`: a separate
  host-admitted phase record with explicit references and ordered deduplicated
  basis of admitted world receipts. The adapter recomputes the phase, epoch,
  cursor and admitted basis and requires exact agreement. Phase certificate
  refs must themselves be allowed and not repurposed observation/feedback refs.
  Withdraw any world basis, even one not changing cursor or phase, and stale
  certificate fails. Real signed certificate generation/verification belongs
  to a trusted owner/timeline integration, not these synthetic labels.

On positive stable findings, historical prediction evidence, phase and basis
refs, and utility supports are propagated as Opportunity provenance; current
Case refs remain distinct. Authority grants are never enlarged. More than
128 total opportunity refs fails the existing C03-compatible bound (do not
truncate away old proof; later native compact authenticated projections
needed). Unfit, stale, unauthorized, invalid streams, and explicit refusal
return internal wait/observe. Usefulness gate (exact or separately existing
transfer mode) is invoked only after current predictor checks; exact mode
tested in this package.

`guarded_pulse` obtains a new stable proposal at each synthetic pulse, with
the exact original Authority.refs. If blocked, it does not hand an actionable
Opportunity or existing old concern to the fixture executor. This blocks only
this guarded pipeline, not arbitrary other host activity. Positive proposals
reuse the original pilot's native C03 competition and C04 independent
authorization/verification. This is synchronous in one fixture; native
cross-process race/atomic admission, real phase source authentication and
actual human feedback/semantic extraction remain NOT_RUN.

## Results and actual path

7/7 tests pass. Tests include current positive fixture effect, first observed
contradiction blocking a previously recorded concern, stale phase/cursor/
scope/basis (even unchanged phase/cursor after a historical withdrawal),
expired condition observation, model revocation and unfit behavior, future/
unordered receipts, wrong receipt type or overlapping role, action success
without observed benefit, explicit action refusal and unchanged native
authority refusal.

Paired diagnostic uses actual original pilot.pulse and Fixture for five
independent sandboxed pulses per arm (fresh local concern/action lists each so
idempotency does not mask opportunity classification). Same visible current
condition/goal, two actual synthetic usefulness receipts, action affordance,
Authority and independent GoalCheck. The static comparator deliberately keeps
its initial fitted partition; guarded comparator rebuilds current lifecycle
from admitted settlements. The independent evaluator reveals a reversal
after step 0, but no world feedback at step 1. First contradictory settlement
arrives before step 2; second before step 3; 16 new observations by step 4.

| pulse | state of admitted predictor | static actual effects | guarded effects |
|---|---|---:|---:|
| 0 | ACTIVE old, actual obstacle | 1 | 1 |
| 1 | ACTIVE old, hidden reversal (no receipt) | 1 | 1 |
| 2 | SUSPECT first contradiction | 1 | 0 |
| 3 | SUSPENDED corroborated | 1 | 0 |
| 4 | ACTIVE replacement, clear | 1 | 0 |

Static 5 actual fixture effects, 4 independently unnecessary; guarded 2 actual
effects, 1 unnecessary. Both succeed mechanically at the invisible reversal
but that effect is not beneficial. Therefore the truthful result is a
**PARTIAL** actual wiring/stop-on-observable-evidence mechanism diagnostic.
It does not detect an unknowable change; no causal claim that general semantic
inference or user preferences are successfully learned. This comparator is
static, not a new claim against adaptive rolling or alternative predictors
(C02.4/4b reports keep those comparisons and negative/noise outcomes). The
primary test is an engineering fixture, not independent free-form data.

Reproduce from `contrib/pisces-h01`:

```sh
PYTHONDONTWRITEBYTECODE=1 python -m unittest -v experiments.care_loop.test_stability_gate
PYTHONDONTWRITEBYTECODE=1 python -m experiments.care_loop.test_stability_gate --compare
```

Raw rows: `results/stability_gate/trace.csv` and `summary.json`.
