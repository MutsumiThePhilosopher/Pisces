# C04.1: learned choice among known public affordances (isolated DEV)

Previously the fixture pilot chose the cheapest of visible alternatives. This
module tests whether verified earlier effects can select a more useful
operation without consulting evaluator-only expected answers. It has **no
actual side effects**; C04 separately enforces the synthetic action boundary.

## Interface

```python
from experiments.care_loop.action_choice import ActionFeedback, select_action

feedback = ActionFeedback(ref, scope, goal, normalized_visible_context, operation,
                          beneficial, at, verified=True,
                          declined=False, valid_until=None)
choice = select_action(affordances, prior_feedback,
    authority=authority, goal=goal, context=visible_context,
    evidence_refs=current_concern_refs,
    allowed_feedback_refs=current_authorized_history_refs,
    now=synthetic_tick, utility_verified=host_utility_signal,
    mode="learned", remaining_budget=available_budget,
    remaining_questions=available_question_cap)
if choice.index is not None:
    selected_public_offer = affordances[choice.index]
```

The original index is stable. `Choice.status` is select or wait, `index=None`
abstains, and score is a shrinkage utility score, **not a calibrated benefit
probability**. `refs` are reasoning provenance (current evidence plus historical
feedback); this does not grant use/writes or automatically bind new C04 action
refs. C04 still requires current concern evidence, authorization and verified
fixture readout.

The caller supplies current authority, utility, remaining resource limits and
prior observations as of the selection tick. No fixture/hidden evaluator,
candidate.expected or action content is provided to the learning routine.
Operation and context are generic typed classes. String ordering
canonicalizes context only (not semantic paraphrases). Public action args are
inspected solely for the allowed synthetic channel and whether multiple
operation-class variants are distinguishable; different payloads of the same
operation cannot be ranked and cause abstention when that operation otherwise
wins. New action keys/text are not features or label lookups.

## Policy

- Same scope and already authorized explicit goal, visible context and current
  evidence; host must affirm upstream utility (not verified human benefit).
- Strictly prior ticks, currently allowed feedback refs, verified Boolean
  benefit outcomes only, max age (default 30), optional exclusive expiry.
  Unverified/unknown results are **missing**, never positive or negative.
  Identical ref duplicates count once; conflicting ref contents fail closed.
- Verified explicit refusal blocks the goal across contexts and is not
  extinguished by aging. Independent owner decline/revocation still required
  in C04 and may be stricter than the currently visible feedback subset.
- Available budget, operation permission and ask channel/quiet/cap checked
  before selection; C04 independently rechecks all gates before execution.
  Defaults for remaining resources mean authority's full allowance; **the host
  must supply actual remaining resources** for a longitudinal comparison.
- Learned mode uses exact canonical visible-context + operation feedback;
  minimum 3 distinct verified outcomes, empirical positive fraction >= .75.
  Score = Beta(1,1) posterior mean (successes+1)/(n+2) minus .2 * fixture
  cost; nonpositive, sparse, conflicting or unobserved alternatives abstain.
  These thresholds are development choices; no calibration/confirmation.
- Fixed first and cheapest baselines share current gate and refusal handling
  but do not use feedback quality. Goal-mean ablation pools across contexts
  (still same scope/goal/verified/fresh outcomes). Learned mode abstains on
  genuinely unseen context, no oracle fallback. Equal-score or unresolved
  payload variants abstain; experiment does not claim the globally optimal
  action among unobserved options.

## Tests and diagnostic fixture comparison

Run `cd contrib/pisces-h01 && PYTHONPATH=. python -m unittest experiments.care_loop.test_action_choice -v`.

18/18 tests pass, including verified wrong cheap option, reordered options,
no payload/expected lookup, sparse/conflicting/missing/future/expired/revoked
feedback, same visible context ambiguity, distinct-context reversal, scope
isolation, refusal, authority/utility/budget/channel caps, unseen actions and
actual fixture effects. To reproduce the included mechanism comparison:

```bash
PYTHONPATH=. python -c 'import json; from experiments.care_loop.test_action_choice import synthetic_comparison; print(json.dumps(synthetic_comparison(), indent=2))'
```

Five deterministic seeds, opaque context labels, randomized new action
targets and candidate order. 60 real **synthetic C04** training effects were
independently checked (the prior negative derives from actual
goal-operation/key mismatch, not an unknown or tool-return string).
Each mode evaluated ten fresh-target in-context worlds and five novel-context
worlds, on separate fixtures with same visible offers and prior evidence.
Results (seeded DEV, not independent confirmation):

| Selector | Known-context verified successes / 10 | Novel-context successes / 5 | Novel abstentions | All synthetic cost units |
|--|--:|--:|--:|--:|
| First | 7 | 3 | 0 | 12 |
| Cheapest | 5 | 2 | 0 | 7.5 |
| Goal-mean | 0 | 0 | 5 | 0 |
| Context operation | 10 | 0 | 5 | 7.5 |

Goal-mean also abstains on all ten known contexts because the constructed
outcomes reverse by visible context. Learned mode only attempts ten known
worlds. It does not discover a new useful operation when its context is
unseen. These authored binary operation-context mappings intentionally
exercise the mechanism rather than model spontaneous human need.
The test independently checks actual simulated read/draft effects but is NOT
evidence of open semantic action generation or real-world useful behavior.
Same-operation content alternatives, delayed/correlated outcomes, feedback
trust, native durable authority and calibrated value remain unresolved.
No external communication, API, production code or additional fees.
