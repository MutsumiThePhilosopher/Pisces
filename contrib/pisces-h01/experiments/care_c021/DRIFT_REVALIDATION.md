# C02.4b: suspended old-epoch revalidation (pre-registration)

Frozen C02.4 falsely suspends under a short noisy burst; clean-tail recovery
takes 29–30 observations. Preserve that negative and unchanged drift.py.
A new isolated subclass uses old-model revalidation in parallel with the
original fresh-model induction/validation path. No changes to previous
thresholds or partition learner, no inference from counterfactual labels.

## Mechanism fixed before runs

After original lifecycle confirmation changes to SUSPENDED, retain the frozen
old epoch as a competing hypothesis, not as an actionable readout. A new
independent old-model revalidation streak starts empty. For each *prospective*
settled observation after suspension:
- evaluate frozen old model on its current facts before adding its observed
  outcome to any fit;
- if unsupported or contradicted, reset streak completely;
- if correct and a distinct configuration absent from **all prior** admitted
  observations, add its independent ref to the streak (replays and duplicate
  configurations supply no new votes; no new evidence supplies no votes);
- require at least **three correct observations of each predicted class**,
  with no intervening contradictory or unsupported settled outcome, before
  restoring old ACTIVE epoch. Append those validation refs to epoch
  provenance. The old model is never refit from this stream.
- in parallel, existing fresh epoch candidate and sequential validation remain
  unchanged. Whichever proof resolves suspension first may activate; old epoch
  retained only if it has passed its stricter diverse prospective test.
  The former C02.4 active epoch after new discovery remains the old hypothesis
  for the next suspension. Restored old epoch does not increment epoch ID.
  Genuine hidden change without settled labels cannot trigger detection.

No new policy grants, no separate fact ledger. Rebuild from actual authorized
receipts after withdrawal. Scope+goal, idempotent/replay, evidence, and explicit
refusal rules from original pipeline unchanged. Do not add silent old-model
fallback during suspended readout.

## Locked DEV evaluator

Fresh seeds 37, 41, 43, 47, 53. Same real unchanged partition learner on random
unique two-field opaque equality examples; seed 16 balanced examples; 64
stream observations per scenario, randomized balanced pair order. Policies:
frozen initial model; all history; rolling 24; C02.4 lifecycle; C02.4b variant.
All predict before any observed outcomes are delivered. Hidden truth stays
evaluator-only, observed receipt may differ under noise.

Scenarios:
- stable: no drift or noise.
- reversal: invert relation after index 8.
- noisy: stable truth, flip receipt at indices 5,16,17,30; test restoration
  without unnecessary forgetting.
- intermittent: invert on [8,20), [36,52); original rule otherwise. Tests
  episodic regime return before and after a learned replacement.
- no-feedback reversal: invert after index 8, no settled outcome after change.

Report actual correct/wrong/abstain, selective accuracy and coverage, false
suspicions/suspensions, step-indexed first return to ACTIVE, count old restorations
and new epochs. Specifically check false old restorations during permanent
reversal (must be 0 in these worlds) and unavoidable first wrong assertion
prior to contradictory receipt; report availability penalty. Unknown
observations and identical observable histories are irreducible, not a
perfect-detection claim. Total 8,000 predictions. No tuning after results or
deployment. Resource metrics CPU/RSS and raw CSV/JSON.

## Results

Five focused tests passed (actual partition-driven suspension/restoration,
permanent reversal, prospective streak reset including unknown feedback,
repeat prior config rejection, and withdrawal replay of acceptance evidence).

8,000 prequential predictions; 7.21 CPU seconds, peak RSS 22.6 MiB. Report
triples are (correct/wrong/abstain), n=320 each:

| scenario | frozen | all history | rolling | C02.4 frozen implementation | C02.4b |
|---|---:|---:|---:|---:|---:|
| stable | 320/0/0 | 320/0/0 | 320/0/0 | 320/0/0 | 320/0/0 |
| reversal | 40/280/0 | 40/5/275 | 200/5/115 | 240/5/75 | 240/5/75 |
| noisy stable | 320/0/0 | 30/0/290 | 75/0/245 | 99/0/221 | 265/0/55 |
| intermittent | 180/140/0 | 40/5/275 | 40/5/275 | 40/5/275 | 90/15/215 |
| no-feedback reversal | 40/280/0 | 40/280/0 | 40/280/0 | 40/280/0 | 40/280/0 |

Under noise, every lifecycle initially suspends at index 17. C02.4b
restores the actual frozen old model at index 23, 6 fresh diverse
observations later (first subsequent correct readout 24). The old C02.4
relearns it as a new epoch at index 58 in 4 seeds and 59 in 1. C02.4b
sustains 82.8% coverage vs 30.9% with no extra wrong assertions; the
third isolated bad receipt at index 30 causes an additional short
suspicion, not a false permanent new epoch. Frozen initial baseline
still best when truth actually never changes. Under genuine permanent
reversal C02.4b does not restore obsolete old model (0/5), activates the
new epoch on index 23 in all 5 like original, first subsequent correct
readout 24. Both retain 5 first wrong assertions (one per environment
before the first contradiction could be observed). No-feedback case
fails identically, as expected.

Intermittent reversals expose a coverage/incorrectness tradeoff:
new module restores old epoch at index 25, accepts reversed epoch at 51
(just before return), and resuspends after subsequent contradiction.
Relative to original, 50 additional correct but also 10 additional wrong
assertions. Selective accuracy 85.7% vs 88.9% and coverage 32.8% vs 14.1%.
This negative matters: finite prospective validation cannot guarantee
that a nonstationary world remains in its current regime. Stricter/noisy
validation must not be optimized against these revealed seeds; next
independent investigation could add explicit context/temporal regime
hypotheses and independently test varying reversal rates and noisy
observation quality. No claim of universal superiority or safe action.

Raw trace and per-seed transitions at `results/drift_revalidation/trace.csv`
and `summary.json`. Frozen C02.4 source and previously reported negatives
unchanged. No external model/API/GPU/deployment. Result **PARTIAL**,
evidence supporting less catastrophic forgetting under bounded transient
noise, not robust open-world continual learning.

Reproduction:

```sh
cd contrib/pisces-h01
PYTHONDONTWRITEBYTECODE=1 python -m unittest -v experiments.care_c021.test_drift_revalidation
PYTHONDONTWRITEBYTECODE=1 python -m experiments.care_c021.test_drift_revalidation --benchmark
```
