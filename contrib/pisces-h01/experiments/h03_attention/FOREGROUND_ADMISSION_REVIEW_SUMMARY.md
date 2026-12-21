# Foreground admission and actual started count

Base `67884f4327b4cb9b067547cecbbcdd65d3cc7292`. Isolated scheduler
regression, no real model/process, production or remote branch change.

The earlier independent audit observed phantom foreground starts. The actual
current race is now reproduced with a real signed Journal: `focus.arbitration`
commits, the worker return blocks, operator signs drain, then return resumes.
The old code had already journaled started=1 but executes zero Host.step
calls; additionally, ordinary drain becomes a Rejected("drain") error and
appears in closed.failures, despite no provider/effect. Force across the same
boundary is real authorization revocation, not an ordinary failure to ignore.

Minimal candidate:
- The existing lease is proposed/admitted by arbitration, not an observed
  launch. Store prior actual started count rather than independently
  predicting the next count. Keep lease ordinal. The event-loop counter still
  increments only after the original final authority gate and immediately
  before creating the foreground task.
- Normal finish writes actual count in the existing runtime.clock event;
  no extra state or journal event is introduced.
- Ordinary drain at the final gate records the existing control outcome
  instead of throwing a cognition error. Immediately return to stop_reason
  so global control priority remains as before; no unnecessary rest/wait.
- Existing shutdown runtime.closed releases any still-admitted focus, uses
  actual local counters, and references the exact prior runtime record.
  Releasing a foreground lease says nothing about model/action settlement,
  whose separate receipts and reconciliation remain authoritative.
- Real force, owner status, budget and actual unknowns retain their
  existing gates. No receipt, permission, migration or budget code changed.

The current runtime row readers are focus/activity, recent focus, paired
exploration routing/diagnostics; none use runtime row started counter to
authorize work. Successor budgets consume the existing summary.started,
which remains actual. Existing signed history is never rewritten. Current
runtime.closed recovery consumers inspect its facts and retain their prior
conditions; new closure can carry a signed runtime-row release too.

The candidate is not a broad END/WAIT/RUN refactor. Static AST opportunity
19 → 20 explicit if nodes (replace an implicit require exception with normal
control), unchanged 7 awaits; stop_reason unchanged 16 explicit branches,
0 awaits. Run has one short-circuit on its existing done cause; shutdown has
one conditional to release an actual outstanding focus, both keep prior
await counts. There is no new mutable lifecycle state or counter: it removes
the conflicting prediction of started, and handles controller closure in
the existing signed transition. A next structural issue is the distinction
between role-only stop at a concurrent admission barrier and global force;
that deserves a separate evidence-driven test without modifying this patch.

Focused tests compare drain (0 starts, 0 ended, zero provider calls, no
blockers, clean signed release), force (real force, no launch), and normal
one launch/one finish. Additional revision/migration/role/budget and image
tests exercise existing scheduler mechanisms. Full managed namespace tests
remain unavailable on this host, as independently reported for the earlier
version. No deployment.

Review-only companion patch from the exact base above yields candidate
tree 32bc807f4351ea984e2e6d73656539e569da2d54 (local a8204dce28e3f1b37c75325f1b57cad8695b1d64).
Observed baseline 3/3 fail, final 3/3 pass in 5.711s; cross-regression 16 pass,
2 skip (namespace unavailable) in 84.509s.
