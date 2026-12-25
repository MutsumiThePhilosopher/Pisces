# C04.2 DEV protocol (written before new fixture run)

C04.1 exact-context selector and C02.2 complete-partition learner remain
frozen. Add C04.2 operation-class selector over admitted past verified
synthetic action outcomes. Use the existing C04.1 current authority gates
(first selector on same full manifest and each singleton): goal, utility,
refs, scope, explicit refusal, budget, synthetic ask channel/quiet/cap.
Feedback current-tick/future, expired, stale, denied refs, unknown and
unverified outcomes excluded. Duplicate concrete context cannot add support;
contradicting outcomes retained and handled by the existing partition.
No candidate expected text or action payload semantics enters learning.

Comparability: for all currently eligible operation classes, intersect
normalized historical contexts with a verified Boolean outcome for every
class; fit each existing C02.2 partition model independently for the same
scope and goal on those matched context signatures only. No borrowing across
goals or scopes. Require the C02.2 default two-sided class/internal validation
requirements and min support 2 per matched selected cell. If any eligible
operation has unknown prediction (missing input, insufficient/ambiguous
model, disagreement/contradiction), the policy conservatively abstains rather
than claim a comparison. Relabel partition True/obstacle as BENEFICIAL, False/
clear as NONBENEFICIAL (this is different from original C02.2 target). Only
predicted beneficial candidates eligible for selection. Score =
C02.2 support/(support+2) minus .2 * simulated cost, not calibrated human
benefit. Nonpositive scores, tied scores, >128 cited refs or distinct payload
variants for the winning operation => abstain. No fallback to cheapest or
evaluator. Report all negatives, unknowns and false positive outcomes.

DEV smoke: five fixed seeds 41-45. Opaque goal, scope, field and object labels,
two independent pair-equality predicates P,Q; two operations check_info and
prepare_draft, each cost as in C04. Both outcomes observed for each training
context through actual isolated C04 tool effects and independent readback;
allowed positive operation determined by a different fixed hidden Boolean
rule per seed: P AND Q, P OR Q, XOR, P AND NOT Q, NOT P OR Q; complement
belongs to other op. Randomly map positive to one op. Train 12 distinct
signatures per cell (48 total, 96 actual effect attempts per seed), no
evaluation targets/future labels. Held-out novel object values: four fresh
signatures per each of the four combinations per seed (80 total); both
predicates may be familiar but concrete assignments are unseen. Additional
held-out recombined objects: two new cross-pair combinations per Boolean
cell per seed (40 total), use only objects seen in training but pairing not
present as a complete context before. This is compositional transfer across
concrete signatures, not entirely new relation types.

Separate stress: same 80 novel signatures with evaluator hidden rule flipped
after training (identical visible inputs). Expected inability to identify
invisible drift; report false verified effects, do not tune on this. Missing
required field: same 80 novel signatures omit one randomly selected field,
must abstain; negative modes may act but no actual semantic information
supplied. Matched-history removal of all feedback for one op must abstain.
Identical-scope but foreign goal, stale/unknown feedback and same-op payload
ambiguity retained as unit negative tests.

Modes fixed first / cheapest / exact-context learned / goal-mean / partition
generalization; same visible alternatives, context, current authority and
prior evidence, same actual C04 fixture tool and independent evaluator
per attempt. Primary metrics correct independently verified effects / all
opportunities, attempts, failed effects, abstentions, simulated cost. Fixed
training attempts common to all and recorded separately. Additional unit
tests can validate protocol edge cases but are not independent confirmation.
Report exact counts; no claims of real human help or semantic generation.
