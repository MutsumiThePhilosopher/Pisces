# C04.3 isolated multi-step planning DEV protocol (before any new run)

Generic finite-state graph over normalized exact typed state signatures; no
prewritten solution path or hidden evaluator in planner. Learn deterministic
edges from at least two distinct admitted, strictly prior, verified actual
before/after synthetic tool receipts for an exact (scope,before,operation).
Unknown outcome absent; conflicting outcomes for an edge disable it, stale/
expired/withdrawn receipts excluded, duplicate ref no extra support. No
unseen full-state semantic extrapolation. Opaque public operation IDs and costs
from authorized tool manifest; standing desired partial state and goal refs
are user/model-visible authorized evidence, not a just-in-time task request.
Require explicit goal, scope, utility signal, live goal/current refs, allowed
actions, available budget, no decline/expiry, and no previously attempted
(state,operation) under same goal. Search bounded Dijkstra (heapq) over
learned edges; plan shows audit path but proposes/executes a single step.
Same gates for lowest-cost known next-edge greedy and direct-only one-step
controls. No arbitrary selection of unknown edges. Replan using actual
verified state and observed transition receipt after every step; contradictory
new receipt disables old transition. Mismatch stops current path, not whole
loop; independent fixture readback checks actual effect. Unknown/accepted-
without-terminal quarantines goal; no re-execution in same context or under
new attempt ID. Authority checked again at execution, no hidden target
changes. In-memory fixture and caller-owned event list only, no real account,
API, network, production Gateway or new dependency.

DEV 5 fresh fixed seeds 701–705; arbitrary opaque state/action IDs. Per
seed fixture graph generated from role topology (only fixture generator
knows roles): cheap trap S→T (.2), escape T→S (.2), primary S→A (.8) then
A→G (.8), alternate S→B (1) then B→G (1), direct S→G (2.5); plus an
unreachable U. Prior training consists of actual isolated owner-reset
fixture tool effects for all 7 edges, two independent trials each;
no labelled preferred route, current goal, or evaluation result in history.
Every verified transition receipt admitted only before evaluation.

For each seed and each mode evaluate a fresh synthetic world with standing
goal G and no current request, budget 4 units, max six steps, same visible
state, tool manifest, past observations and gate. Groups:
1. Stable: independent readback confirms each effect; goal check against
   standing desired state. Compare goal success, cost, number steps and
   mismatch vs greedy & direct one-step.
2. Revoked primary permission: primary initial op removed before planning,
   no attempts at revoked op; support alternate/direct if allowed.
3. Unreachable standing goal U: plan and direct must abstain, greedy may
   take known edges and waste cost; no claim success.
4. Hidden drift primary edge now S→T instead of S→A, same initial visible
   plan inputs as stable. Expect first primary plan mismatch cannot be
   prevented by historical data; independently checked actual after becomes
   a new admitted transition receipt, advance synthetic time and replan
   from T (old edge conflict disables future use); no retry attempted edge.
5. Stale: all historical receipts too old, all modes abstain.
6. Unit separate: authority withdrawn after proposal before stepping,
   insufficient/unknown/conflicting receipts, exact duplicate refs,
   missing goal/current evidence, unknown post-effect and accepted-only
   crash/restart; no duplicate/retry even across new IDs.

Main attempts verified against actual fixture state independently of
policy/declared expected output. Report all failures/abstentions, no
natural-language/hidden-world generalization, no real human helpfulness
claim. Costs are synthetic units, no real fees. Preserve raw per-step plans,
receipts, actual traces, metrics and limitations. Test execution unchanged
if evaluator score metadata altered (planner never sees it).
