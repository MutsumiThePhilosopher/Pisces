# Baseline & integration boundary

Public ref checked via GitHub: `maintenance/checked-handoff` SHA
`3ec8497a52c09b352f122e67949d5ef7a7fe7b59`. The isolated working
directory was created by git archive of this exact locally available object,
not the modified CWM R51 tree. Public branches also checked: pisces/h01-dual
9b1eb00568203f2906f4501f9483d6660fce3176, owl/h03-h02-source-rc
99b19e8dbdacf0d74b586c7df6b8ea98ec454344, owl/h04-h06-cwm-v4.6
fe0ca22e883c4021e68c18a94762705f508e09ce.
The latest longhead R64 source was not supplied; its report is not an
implementation dependency. No private data, API, GPU, deployment, network
tool calls in the experiment, or remote push. Python stdlib + existing code.

## Mapping

| Existing source | Actual role | CP0 boundary |
|---|---|---|
| continuity/journal.py | signed native trajectory reduction, versioned records and domains | no changes; synthetic events are a fixture, not native receipts |
| continuity/scope.py | retired_steps, retired_notes and authorized dialogue source filtering | production adapter must apply current scope, withdrawals and signed provenance before projection |
| continuity/current_fact_index.py | disposable, scope-bound current fact coordinates | no second durable store; replay is pure |
| continuity/cwm_sources.py | collects signed actual receipts tied to current workset | future semantic extractor must not manufacture facts from model guesses |
| continuity/cognition_motivation.py | proposal-only information gain, eligibility, cooldown | reuse existing entropy where applicable; no external probe |
| continuity/grounded_motivation.py | native covered outcome/probe feedback | future signed feedback adaptation; not yet connected |
| continuity/cognition_attention.py | evidence-constrained selection, scope, finite slots and byte budget | actual selector called by bridge.py in tests, not production election |
| continuity/common_workspace.py / cognition_loop.py | native workspace and owner scheduling | no modifications or separate daemon |
| continuity/gateway.py / ledger.py | execution permission, budgeting | no execution path in Care CP0 |

No model-backed semantic extraction or externally executed help is implemented.
Candidate generation is deterministic diagnostic scaffolding, not autonomous
understanding. Formal native source integration, real-world capability and
C03–C06 are NOT_RUN. Scope supplied to experimental functions is a test
boundary, not the existing signed authorization system.
