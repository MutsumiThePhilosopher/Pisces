# C04.3 observed-consequence multi-step planning (isolated DEV)

Purpose: a standing desired state may require several coordinated actions
even when the user has not assigned a current task. This prototype tests
cost-aware planning among learned synthetic tool effects, not an open-world
semantic planner or formal authorization Gateway.

## Interface and safeguards

```python
from experiments.care_loop.plan import (
    TransitionReceipt, StandingGoal, PlanAuthority, Tool, PlanFixture,
    plan_next, execute_step, remaining_plan_resources
)

goal = StandingGoal(id, scope, desired_visible_partial_state, goal_evidence_refs)
authority = PlanAuthority(scope, allowed_refs, allowed_operations,
                          authorized_standing_goals, budget)
remaining, blocked, unresolved = remaining_plan_resources(action_journal,
                                                            authority, goal)
choice = plan_next(visible_state, goal, public_tools, authorized_past_receipts,
                   authority, current_refs=current_state_evidence, now=tick,
                   utility_verified=True, remaining_budget=remaining,
                   blocked_edges=blocked, mode="plan")
# Caller must independently authorize and avoid continuing unresolved work.
if not unresolved and choice.status=="select":
    result = execute_step(step_id,choice,visible_state,goal,public_tools,
                          authorized_past_receipts,authority,owner_fixture,
                          action_journal,current_refs=current_state_evidence,
                          now=tick,utility_verified=True,mode="plan")
```

Only exact typed before/after state signatures and public operation IDs
are used. Goal is a partial desired state supplied by the authorized owner,
not a hidden test target; no current-request argument exists. `utility_verified`
is an upstream host signal, not measured real human benefit. Each edge needs
two distinct prior admitted verified receipts. A duplicate ref does not
strengthen it; a conflicting ref fails closed; opposed after-states for
same before+operation disable edge. Unknown/unverified/withdrawn/stale/
expired/future receipts do not supply edges. Exact complete same-schema
states only; no semantic extraction, new object transfer or guesses across
missing state values. Fixed bounds for tool/state/history/reference capacity;
no unbounded search. With positive publicly authorized costs, heapq computes
a shortest learned supported path within current budget. Greedy chooses
lowest-cost next known edge; one-step chooses only an immediately
goal-satisfying edge. Same input/authority gates.

Choice includes entire proposed path for audit but execution **only one
first step**. Current grant, evidence, expiry, utility, actual current state,
budget and all learned path supports are rechecked; stale plan cannot
authorize a different effect. No second persistent fact database. The
in-memory PlanFixture contains only synthesized hidden tool transitions and
logs actual mutation; planner never receives fixture. Executor writes
reservation into caller-owned append-only list before fixture action.
Independent after-state readback, not self-reported status, confirms
success/mismatch; the latter yields a verified actual transition receipt.
Host may admit it and replan next tick from that observed state. Known
mismatch stops current path; uncertain effect/accepted-without-terminal
quarantines goal and is not retried, even with new step id. Already
attempted exact (state,operation) under same goal is blocked. Caller retains
authority, history and action journal across ticks; renewal/reconciliation
not modeled. In-process lock only; caller must persist receipts for actual
restart durability. Tests serialize and replay accepted-only crash log;
no native cross-process/durable Gateway evidence is claimed.

## DEV (pre-execution PLAN_PREREG.md)

Five fixed fresh seeds 701–705, opaque labels. 70 actual synthetic prior
tool effect trials (two for each edge per world) using owner-controlled
fresh/reset fixture instances. Reset/setup is free in this fixture and not
a claim about real exploration cost. Three policies × five conditions ×
five seeds = 75 evaluated worlds. Goal success checked independently from
final actual fixture state, and every action from actual readback.
Simulated budget four units per world.

| Condition | Plan reached /5, steps, total cost | Greedy reached /5, steps, total cost | One-step reached /5, steps, total cost |
|--|--|--|--|
| Stable | 5,10,8 | 5,20,10 | 5,5,12.5 |
| Revoked primary action | 5,10,10 | 5,20,12 | 5,5,12.5 |
| Unreachable | 0,0,0 | 0,20,10 | 0,0,0 |
| Hidden primary transition drift | 5,20,15 | 0,15,6 | 5,5,12.5 |
| Stale history | 0,0,0 | 0,0,0 | 0,0,0 |

Stable two-step plan reduced simulated cost 20% vs greedy and 36% vs
direct, at extra step count compared to direct. No unauthorized operation
in any actual effect; all simulated budgets respected. All 15 paired
stable/drift first Choices exactly equal (visible input/history identical).
**Critical negative:** the plan made a wrong first transition prediction
in all 5 hidden drift worlds; this cannot be detected with prior identical
observations alone. The independently measured mismatch was admitted as a
new contradictory edge, causing old edge to be disabled and replan through
alternate route, eventually satisfying all five desired states. Greedy
got trapped and failed all five; direct unexpectedly remained optimal
under this particular change (2.5 vs revised plan's 3 simulated units).
Do not conceal this cost of replanning or infer that multi-step algorithms
always outperform one-step. Results reflect one deliberately small authored
role topology with randomized opaque names and deterministic transitions,
not a held-out real life or arbitrary unseen graph family. No evidence
of learned natural language, free goal generation, hidden drift detection
before effect, or actual human benefit.

14/14 unit tests passed, including exact optimal route, current authorized
standing goal, independent actual effects across two steps, revoked-after-
proposal, stale/conflicting/unknown/sparse history, unreachable/missing
goal, budget, unknown quarantine and accepted-only crash/restart. Raw
training and per-step choice/results and final states saved in
results/plan_{training,raw,summary}.json. DEV CPU/wall ~0.055 seconds,
peak RSS 15,744 KiB, no external/API/GPU/fees. No changes to C04.1/C04.2,
the integrated pilot, or production code.

Reproduce locally:

```bash
cd contrib/pisces-h01
PYTHONPATH=. python -m unittest experiments.care_loop.test_plan -v
PYTHONPATH=. python - <<'PY'
from experiments.care_loop.test_plan import run_dev
import json
print(json.dumps(run_dev()[0],indent=2))
PY
```
