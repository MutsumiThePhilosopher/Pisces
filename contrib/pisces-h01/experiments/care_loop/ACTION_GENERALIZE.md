# C04.2 matched-context typed operation generalization (isolated DEV)

The previous C04.1 operation learner abstained on unseen exact contexts. Here
we reuse the **frozen** C02.2 complementary partition model on prior verified
action effects. This is generic typed relation learning, not semantic
extraction or a new scheduler/authority. C04.1 exact/first/cheapest and
goal-mean controls remain unchanged.

```python
from experiments.care_loop.action_generalize import select_generalized_action
choice = select_generalized_action(
    affordances, feedback, authority=authority, goal=goal,
    context=visible_context, evidence_refs=current_refs,
    allowed_feedback_refs=admitted_history_refs, now=tick,
    utility_verified=host_utility_signal,
    remaining_budget=available_budget, remaining_questions=available_questions,
)
```

Returns same Choice record as C04.1 with original index; no candidate effect
or authority. Initial C04.1 first-mode gate is used only for permission
checks on actual public offers, not selecting the returned operation. Current
scope, explicit authorized goal/utility/current refs, budget, independent
refusal/decline, quiet/channel and ask cap all retained. History must be
currently admitted, strictly prior, fresh, verified Boolean outcome. Caller
must provide valid actual history prefix and remaining resources. Unknown
outcomes never become negatives. Prior references are provenance only; C03
and C04 must independently bind/validate them if included in a concern.

For every eligible operation class require matched historical context
signatures with its own observed settled outcome; use intersection across
all eligible classes, avoiding unequal observable context opportunity.
Multiple observations of same signature cannot inflate partition support.
Fit a distinct C02.2 partition for each op with same goal/scope and matched
contexts. Original `obstacle=True` label explicitly reinterpreted as
**beneficial**; `clear=False` is nonbeneficial **only for this action choice
target**. Model fits/support checks unchanged: complete internally validated
minimum-width partitions, all agree; two-sided history and required fields;
unknown never masquerades as known negative. Comparison abstains if any
eligible operation is unknown or below minimum cell support. Among supported
beneficial alternatives: score = support/(support+2) - .2 * synthetic cost.
No benefit calibration; require positive score, no score tie, no unresolved
same-operation payload variants, max 128 cited refs. Matched contexts are
observable support, **not proof of randomized causal identification in real
action logs**. Strict matching may be sparse in ordinary behavior without
counterfactual exploration; no extrapolating to entirely new operations or
unmatched histories.

## Frozen DEV results

Pre-execution protocol: ACTION_GENERALIZE_PREREG.md. Five fixed seeds
41–45, 480 actual isolated C04 training effects (2 operations in 240
distinct contexts; cost 360 synthetic units, no actual fees), independent
fixture readbacks used for labels. Opaque symbols, candidate action order
randomized; fixture Boolean target rules withheld from the learning policy.
Independent unit diagnostics: **10/10 passed**.

Each mode uses same existing affordances, allowed refs and history; every
attempt executes through C04 fixture and independent post-effect verifier.
“Success” here means exact synthetic target achieved; “failure” means an
actual mismatch. No human benefit claim.

| Selector | Novel objects, success /80 | Recombined seen objects, success /40 | Hidden drift successes /80 (failures) | Missing field attempts /80 |
|--|--:|--:|--:|--:|
| First | 49 | 17 | 31 (49) | 80 |
| Cheapest | 40 | 20 | 40 (40) | 80 |
| Exact C04.1 | 0 (80 abstain) | 0 (40 abstain) | 0 (0; 80 abstain) | 0 |
| Goal mean | 48 (16 fail,16 abstain) | 24 (8 fail,8 abstain) | 16 (48;16 abstain) | 64 |
| C04.2 partition | **80 (0 fail)** | **40 (0 fail)** | **0 (80 fail)** | **0** |

C04.2 all-attempted synthetic cost: 60 on 80 novel objects, 30 on 40
recombinations, 60 on 80 hidden drift cases, 0 on 80 missing-field cases.
Known novel/recombined 120/120 compared to cheapest 60/120, first 66/120,
goal mean 72/120 via 96 attempts. The exact-context learner correctly
abstains on unseen full signatures but contributes no verified outcomes.

**Critical negative:** all 400 paired novel/hidden-drift mode decisions had
identical visible inputs, public manifests and choices. Invisible target
rule flips make all C04.2 novel choices wrong (80/80). Neither additional
relation fitting nor evaluator leakage can be called a solution. A next
phase needs actual consequential feedback, drift uncertainty detection and
independent future tests; C04.2 has no online update or automatic
compensating/retry authority. Missing input abstention is safe but can also
suppress opportunities; asks require independently grounded C02
discriminators rather than inventing missing facts.

DEV measured wall 9.050s, CPU 9.020s, peak RSS 18,304 KiB for all modes and
480 training attempts. Repeated model fitting in this diagnostic is
intentional (current proof of lawful history rebuilt each call), not a
production throughput result. Raw training receipts, per-mode results,
visible inputs, post-effect outcomes and summary retained in
`results/action_generalize_{training,raw,summary}.json`. Frozen DEV not
independent confirmation; novel concrete object and pair combinations
within known typed Boolean law families, not unseen goal/relation types or
natural-language independent human assistance. No API, real account/network
actions, production changes, GPU or additional fees.

Reproduce:

```bash
cd contrib/pisces-h01
PYTHONPATH=. python -m unittest experiments.care_loop.test_action_generalize -v
PYTHONPATH=. python - <<'PY'
from experiments.care_loop.test_action_generalize import run_dev
import json
summary,training,records=run_dev()
print(json.dumps(summary,indent=2))
PY
```
