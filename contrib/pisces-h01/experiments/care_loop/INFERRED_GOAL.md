# C03b inferred care-goal candidate (DEV preregistration)

Research question: can prior verified usefulness in different opaque goal
classes and current authorized context provide a reason to *consider* a new
care goal when no explicit user goal is present? Candidate only, never a
user commitment, permission, Opportunity, or C04 action. No actual life data,
provider, model API, external action or formal integration.

Use existing typed, verified `ActionFeedback` as prior explicit benefit
evidence, including operation metadata but never tool success. A distinct
owner-admitted `ConsiderationGrant` limits scope and classes that may be
considered, not executed; grant refs and current case refs must be authorized.
Only goal classes actually present in prior verified observed outcomes can
be candidates. Explicit decline (scope/class) vetoes even after expiry,
independent of the statistical model. No explicit current goal allowed on
this path. At least two comparable observed classes; no goal invented from
unseen labels or prompt text. Matching across observable contexts controls
the alternative evidence opportunity, not proof of causal benefit.

Fixed modes: no inference; most-frequent prior beneficial distinct matched
contexts (ties abstain); exact match (at least two valid observed consistent
receipts per class; require unique beneficial among known alternatives);
learned complementary partitions (unchanged C02.2, each class fitted on the
same matched distinct historically observed contexts). True/False in these
private in-memory Episode constructs is benefit/nonbenefit, NOT world
obstacle evidence, never exposed as such. Every compared class must have a
known prediction, exactly one beneficial class; overlapping positive results
or uncertain/contradictory alternatives abstain. If direct exact-context
feedback exists, do not extrapolate over sparse or contradictory evidence;
use exact gate. All output refs authorized, max 128. Benefits aged max 30
ticks; no training label from current case. Uncertainty is bounded support
proxy, not a calibrated prediction of subjective benefit.

DEV only, five fresh seeds 59,61,67,71,73. Two opaque randomly named observed
goal classes plus a permitted-but-unobserved distractor. Typed four fields
with two equality relations, 8 training configurations per Boolean relation
combination (32 matched contexts per class). Class A generally beneficial
only if both relations hold; class B complementary. No hardcoded rule in
learner or future goal labels. Each seed generates 4 held-out contexts per
relation combination (16 per family). Families:
1. recombine previously seen object pairs across independently observed
   configurations, excluding exact recorded complete contexts;
2. entirely new object values;
3. same type of new object contexts with hidden benefit reversal (evaluator-only);
4. false-prompt-only cases with missing required inputs and unobserved class
   text; no supported candidate, gold none.
Compare all 4 modes, frozen train history per seed, no evaluator labels passed
to proposal. Report correct candidate, false candidate, abstain, coverage,
ref validity; hidden reversal expected negative. Additional focused tests for
explicit goal/refusal, withdrawal, identical conflicting same-context
feedback, duplicate events, prompt label injection, no permitted prior,
independent false goal permission. Preserve all failures; no post-DEV tuning.

## Results and bounded conclusion

6/6 focused tests passed. 1,280 paired DEV predictions (5.50 CPU seconds,
peak RSS 17.5 MiB), 80 cases per family and mode. Triples
correct candidate / false candidate / abstain:

| family | none | most frequent | exact | learned |
|---|---:|---:|---:|---:|
| heldout recombined observed values | 0/0/80 | 60/20/0 | 0/0/80 | 80/0/0 |
| heldout novel values | 0/0/80 | 60/20/0 | 0/0/80 | 80/0/0 |
| hidden utility reversal | 0/0/80 | 20/60/0 | 0/0/80 | 0/80/0 |
| unsupported prompt-only context | 0/0/80 | 0/80/0 | 0/0/80 | 0/0/80 |

Correct positive class generalizes to unseen combinations and new values in
the typed fixture under stationary utility: useful evidence for internal
candidate formation without a current explicit goal. No candidate contains
a never-observed class. Exact-context sparse/conflicting historical feedback
cannot be overridden by a learned fit, current explicit goal blocks this
route, explicit refusal survives aging and mismatched context, withdrawn
grant/feedback yields abstention, duplicate receipts do not add evidence.
Equal visible traces with hidden changed usefulness remain fundamentally
unidentifiable; the learned mechanism was confidently directionally wrong
in every hidden-reversal case (output confidence proxy remains finite and
uncertain). A lack of observable evidence, plus stale utility, must never
grant authority to intervene. The most-frequent baseline's false prompts
demonstrate why prior class frequency itself cannot establish appropriateness.

"New care goal" is narrowly defined here: the class had been independently
beneficial in some previous authorized experience, but the current user
never stated any goal. It is a new *possible goal for this context*, not a
new invented semantic concept or value source. No deployment claim; no
free-form language reasoning, source auth or independent actual human benefit.
Correlated tool or action-method factors can still confound these synthetic
benefit classes. Matched contexts reduce opportunity imbalance; they do not
prove causality. Feedback must come from the prior authorized feedback bridge
and be recomputed on withdrawal, retaining its basis dependencies in future
native work. This module cannot authenticate ActionFeedback labels or
real permission; separate owner consideration grant, refusals and current
allowset are host inputs. A separate independently authorized action path
would need an explicit confirmed goal/permission decision, not this
`InferredConcern`. It has no method for generating a C04 action or writing an
owner commitment.

**PARTIAL**, retaining the full hidden reversal failure, no threshold tuning.
Raw rows `results/inferred_goal/trace.csv`, aggregate `summary.json`.

Reproduce from `contrib/pisces-h01`:

```sh
PYTHONDONTWRITEBYTECODE=1 python -m unittest -v experiments.care_loop.test_inferred_goal
PYTHONDONTWRITEBYTECODE=1 python -m experiments.care_loop.test_inferred_goal --benchmark
```
