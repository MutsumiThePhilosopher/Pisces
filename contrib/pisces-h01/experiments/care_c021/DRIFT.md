# C02.4 dynamic belief lifecycle (pre-registration, before execution)

## Frozen design

Use unchanged C02.2 partition.train/predict. For one admitted scope+goal, initialize
from 16 settled sequential records, then predict each incoming observation
before receiving its outcome. No hidden drift timestamp, no world labels for the
learner, no silent state changes driven just by elapsed time. Model receipts
have monotone sequence numbers; unknown outcomes do not review, fit, or count
as agreements. Identical source refs are idempotent, conflicting IDs fail;
other scope/goal ignored. On withdrawal, rebuild the lifecycle from the
admitted ordered stream rather than preserving contaminated learned state.
This is a disposable research reduction, not a second Journal or a scheduler.

Fixed lifecycle:
- ACTIVE: freeze current epoch model. First *settled, distinct-signature*
  contradiction to a supported finding -> SUSPECT, abstain externally thereafter.
- SUSPECT: compare subsequent settled distinct configurations against frozen old
  model. A second distinct contradiction among four comparable observations
  (including the first) confirms SUSPENDED/new epoch. Two distinct agreements
  before confirmation restore old active model; unsupported comparisons do not
  advance these counts. Repeated identical configurations cannot manufacture
  confirmation. No evidence triggers no transition.
- SUSPENDED: use only receipts at/after the first suspicion in this candidate
  epoch; a bounded 24 distinct-signature recent window. Fit partition candidate
  after ≥12 distinct settled samples with both labels ≥4; only internally
  validated fitted partition accepted as candidate. Separate sequential
  confirmation uses at least four *new distinct configurations* not in candidate
  fit, two per class; all predicted correctly before labels arrived. If any
  wrong/unsupported candidate readout, discard it and refit on fresh bounded
  data after the receipt (not a reset to old facts). Once validated, set ACTIVE
  in new epoch. Prior old scope+goal and explicit refusal policy remain independent.
- Finite view capacity 4,096 source receipts; report failures. No attempt to
  detect an invisible change from unobserved labels.

Matched baseline policies: frozen initial model; all admitted settled history
refit; rolling last 24 distinct settled configurations refit; lifecycle. All
receive identical past admitted observation/feedback stream. All models use
same partition implementation and evidence constraints. Repeated config
feedback stays visible for conflict but does not manufacture state support.
No benchmark labels leak into candidates or fitting beyond prior observed
settled outcomes.

## Evaluator design locked before runs

Five seeds (17, 19, 23, 29, 31). Unique randomized opaque object values and
two factual fields; per-sample equality/inequality schedule balanced in pairs
with randomized order. Outcomes are generated from equality in stable period;
flip after step 8 for reversal conditions. Each seed gets the same 16 balanced
seed receipts and 40 stream events per scenario. Four scenario families:
stable, abrupt reversal, stable with isolated/burst noisy receipts at stream
indices 5, 16, 17, 30, reversal with no settled outcomes after the flip.
Latent evaluator truth stays separate from receipt noise, no future truths are
passed to model. Case contains current observed facts and evidence reference.
Each candidate policy predicts before outcome is revealed; record status,
reason, evidence refs and subsequent lifecycle state. Report per-phase wrong
assertions (truth disagrees), coverage, selective accuracy, transition delays
relative to first actual contradictory available receipt and latent drift
index, recovery delay (first ACTIVE new epoch correct supported readout),
false alarms under stability/noise, plus abstentions. No-new-evidence reversal
should remain unidentifiable; report wrong assertions instead of hiding.

Tests: duplicate receipt idempotence, wrong-scope isolation, refusal still vetoes
(after relearning), unknown feedback neutrality, no silently accepted backdated
or conflicting receipts, withdrawal replay equivalence. No held-out confirmation
claim; these are DEV scaffold and explicit diagnostic limits. No GPU/API,
external actions, actual people's data, or changes to production.

## Primary DEV results

3,200 prequential predictions, 20 paired seed/scenario streams, 2.24 CPU s,
peak RSS 17.8 MiB. Raw `results/drift_c024/trace.csv`, per-seed transitions and
summary `results/drift_c024/summary.json`.

All policy columns below are (correct / wrong / abstain), n=200 per condition:

| condition | frozen | all history | rolling 24 | lifecycle |
|---|---:|---:|---:|---:|
| stable | 200/0/0 | 200/0/0 | 200/0/0 | 200/0/0 |
| abrupt reversal | 40/160/0 | 40/5/155 | 80/5/115 | 120/5/75 |
| noisy stable | 200/0/0 | 30/0/170 | 30/0/170 | 75/0/125 |
| reversal with no feedback | 40/160/0 | 40/160/0 | 40/160/0 | 40/160/0 |

Reversal lifecycle: 5/5 detected at the first observed contradictory receipt,
5/5 corroborated on the next distinct contradictory receipt, first correct new
epoch readout exactly 16 observations after change in all seeds. Wrong first
readouts are unavoidable here before feedback. No evidence reversal had zero
detections and no improvement, explicitly retained.

Unexpected cost: stable environment with four noisy feedback events produced
10 suspicions and 5 false suspensions. No recovered new epoch by stream end.
The noisy-stable frozen learner wins decisively. This is not a universally
better belief policy; a false suspension can prevent correct conclusions long
after a noisy cluster. The question of recovery after clean evidence needs
further examination.

## Post-DEV recovery extension (pre-registration before extension)

Preserve the primary 40-step raw negative unchanged. Without adjusting any
threshold, extend all five noisy-stable sequences by 40 new clean observed
outcomes (separate deterministic generators seeded with seed+1000; unique
tail fact values/prefix). No new changes/noise. Compare the same 4 policies,
report correct/incorrect/abstain on the clean tail and whether/when candidate
epoch finally recovers. Additional 800 predictions; exploratory after
observing the primary result, not independent confirmation or tuning. The
restoration delay is measured from the *last noisy observed receipt* at index
30 as well as from start of tail.

## Recovery extension results

800 additional predictions, 3.05 CPU seconds, peak RSS 15.5 MiB. Clean-tail
correct/wrong/abstain: frozen 200/0/0, all-history 0/0/200, rolling 125/0/75,
lifecycle 104/0/96. The lifecycle recovered in **5/5** seeds 29–30 observations
after the last noisy receipt, with zero wrong readouts on the clean tail.
Thus false suspension was reversible on these synthetic worlds, but recovery
was slower than rolling and had a major availability penalty. Do not ship the
thresholds as a production solution. A future controlled experiment should
contrast old-epoch revalidation against forced new-epoch fitting under transient
noise, while still suspending unsupported assertions and using held-out streams.

The primary 3,200 predictions and extension 800 are preserved separately; no
parameter adjustments made after seeing the primary results. Total benchmark
CPU 5.29 seconds (excluding unit tests). No actual actions; refusal policy
tested through unchanged C02.1 utility authority adapter. Entirely absent
feedback remains unresolved. Report as **PARTIAL** synthetic drift mechanism
evidence, not general continual semantic or personal learning.

Reproduce from `contrib/pisces-h01`:

```sh
PYTHONDONTWRITEBYTECODE=1 python -m unittest -v experiments.care_c021.test_drift
PYTHONDONTWRITEBYTECODE=1 python -m experiments.care_c021.test_drift --benchmark
PYTHONDONTWRITEBYTECODE=1 python -m experiments.care_c021.test_drift --extension
```
