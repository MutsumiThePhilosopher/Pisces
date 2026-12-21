# Pisces H05-P0 — requirements and baseline freeze
Research-only, 2026-12-21; operator instruction is the present P0 request. Implementation evidence is separate from these planned tests.

## Source register (exact originals inspected)
| Source | Identity/verification | Scope |
|---|---|---|
| H05 v1.0, attachment | [operator-provided original]; 428/428 lines, 51,969 bytes reported | Explicitly design-only until operator requested P0; P0 now requested. Sections 1, 4-9, 11-13 govern. |
| H02 v1.0 | [operator-provided original]; 389/389 lines | Dynamics/Soma/H02-P0 separately; H05 takes only soft readouts and never becomes a H02 owner. |
| H03 six-version ZIP | [operator-provided original]; byte hash 834e6a720f03672aa452135ded4d79fed3f14a918ada8db7f82a16aa7c2c1fd0 verified against H05 §14 on cached ZIP; README and actual alpha.1/.2/.3/.4/beta/v1.0 originals inspected | H03-alpha.3 unified attention, alpha.4 one event-owner and local calculation, beta.1 shared recall, beta.2 H02-powered DMN, beta.3 heterogeneous compute. |
| PS v0.1 | [operator-provided original]; 790/790 lines | Original PS-01 through PS-28. |
| PS v0.2 | [operator-provided original]; 732/732 lines | Functional requirement sections unchanged modulo PS-19 cross-reference to newly recorded resource conditions; extra RES-C01–06. No old GPU or provider budget constitutes current permission. |

H04 full specification not found in the H05 source register; keep a future read-only interface for authorization-scoped autobiographical and social experiences. Do not invent a second H04 or assume H04 is implemented.

## Fixed reference snapshots; not production authorizations
Public GitHub branch heads resolved by branch searches and commit fetches, 2026-12-21:
| Branch | exact SHA |
|---|---|
| pisces/h01 | 5d9ff29636179ac4de7405b4e7eb6298acf64f72 |
| pisces/h01-dual | 9b1eb00568203f2906f4501f9483d6660fce3176 |
| owl/h01-dual-integration | 52f83c4785cbb9f1005addc7ba115b2215eaa3b9 |
| H03-alpha.1 | ecac6734498e884ca06b417e95e4f4682d7d5881 |
| codex/h03-alpha.2 | a1561f2649b6d1c9b2f446622ceeacb0b87bfc51 |
| owl/h03-alpha.2 | 80de3b6170a95cdbb387349ee398d5fd8c4c68e1 |
| owl/h03-alpha.3 | ee373269307478f8b3fcbc4ef40a41bd8c541fb8 |

Branch search found no H02, H04 or H05 match. H05 v1.0's reference e6fffed is superseded by ee37326, whose changed files are only review document and patch, not native runtime integration. The latest published H03 snapshots are not one combined live runtime. Do not use unverified UI/worker report as deployed SHA.

Evidence limits, from fixed GitHub paths:
* [H01 verification](https://github.com/MutsumiThePhilosopher/Pisces/blob/5d9ff29636179ac4de7405b4e7eb6298acf64f72/contrib/pisces-h01/docs/verification.md) reports H00/H01 Ubuntu 122/122 on source snapshots 1bec519 and 94d2c67 with some branch subchecks skipped; cloud H00 119/122/H01 120/122, common host kernel termination failures. Historical extension 187 passed. H01 real Terra session PARTIAL and B01-B05 DEFERRED. These are provenance reports, not reruns for P0.
* [Alpha.2 agency report](https://github.com/MutsumiThePhilosopher/Pisces/blob/a1561f2649b6d1c9b2f446622ceeacb0b87bfc51/contrib/pisces-h01/docs/h03-alpha.2-unified-agency.md) explicitly reports offline four arms and simulated period receipts, real dual-backend/real messaging isolation not passed. New agency defaults off. owl alpha.2 commit reports 16 offline tests.
* [Alpha.3 unified review](https://github.com/MutsumiThePhilosopher/Pisces/blob/ee373269307478f8b3fcbc4ef40a41bd8c541fb8/contrib/pisces-h01/experiments/h03_attention/UNIFIED_SCHEDULER_REVIEW.md) records 47 pass, 2 skip, 9 subtests for exact assembled tree 4e7c410c8b55920f17a4dadabb579f3128dbc9ae. Earlier 62 test run 39 pass, 21 fail, 2 skip; 13 failure IDs also in frozen baseline, 8 new peer/image failures corrected later. Review-only, not live.
* [Owner state review](https://github.com/MutsumiThePhilosopher/Pisces/blob/ee373269307478f8b3fcbc4ef40a41bd8c541fb8/contrib/pisces-h01/experiments/h03_attention/OWNER_DERIVED_STATE_REVIEW.md) reports 22 pass/9 subtests, applied tree cf0ab750368118e1e1e78e6a84c697e804d57172; no real provider. Production H02/H03 integration/acceptance is NOT_RUN here.

**Direct P0 baseline:** isolate the research harness with its own reproducible source and dependency freeze, refer to the above immutable SHAs for host contracts. No candidate/native patch applied, no production branch change. Do not claim a combined H02/H03 acceptance baseline. Later shadow/integration only when direct passed versions become available with exact configurations/authorization.

## P0 entry/exit
1. Uniform six-method pure computation API: initialize(model version, scope, seed), observe(authorized event feature), advance(elapsed active time, tick budget), readout(current query), feedback(verified outcome), checkpoint(state + model hash + watermark). Separate event clock k from internal tick t; consume event once. No additional controller, daemon, truth database, identity, action, messaging, external model, network tool, budget rights. CPU-only, synthetic/public data, no RunPod or fee.
2. H-mixed may use authorized recall derived from existing traj/Journal in future: local indexing/semantic candidates are hypotheses, not fact writes. P0 synthetic H-mixed path is function test only (no real model). N-closed independently isolated: historical encoder gets only history; freeze weights, then generate current question; no original text, event transcript, question/answer/hidden world state, historical embedding table or reversible ID lookup; model load restricted to bounded numeric state, public model parameters and current question. Report actual reads and enforcement; a monkeypatch or interface convention alone is PARTIAL.
3. Baselines: GRU/LSTM, static pooled vector, frozen state, no state; equal information, state bytes, parameter count, actual operation/time budgets separately recorded. At least three independent train seeds, paired per episode/world; lock train/val/test worlds, source groups, random names/wording/time/rules, keep at least one unseen family as transfer; retain failure cases. Tasks: delay/state tracking, entity-relational composition, dynamic/future prediction (including change/noise); never provide future questions at encoding time. Generator internal truth remains evaluator-only.
4. Train actual BPTT through history writes / internal tick / relevant readout; log nonzero gradients plus causal ablations, not gradient norm alone. Use fixed available readout step or independently calibrated stopping; no retrospective best-step scoring. CTM upstream commit + paper protocol pin, CPU smoke and reduced training; official original task reproducibility stated separately from reduced/custom. CMM and Plastic CTM minimum independent mechanism probes. No upstream brand inference. Record parameters, model/encoder IDs, optimizer, exact seeds, data/manifest hashes, training/latency/RSS, state bytes, failed evidence.
5. Tests N01–N09 as listed in traceability. N10–13 full integration/cost/real runtime remain NOT_RUN. PS-06/08/09 separate mechanism, task behavior, transfer and sustained operation rows: even all P0 tests passing leaves strict open listening/no-source coding, equal-resource text comparison and real extended deployment unproven.
6. Future interfaces are design only. H01 fact source, H02 soft dynamics, beta.1 legitimate index, alpha.3 one authority, alpha.4 one managed clock, Gateway/Ledger/permissions/stop unchanged. Terra/Flash context and approved prefix caching untouched. No alpha or beta advancement without operator deciding after evidence.
7. Preregister gate prior to blind evaluation: suggested meaningful gain >=5 percentage points vs matched shallow/equal-compute baseline on at least one previously unseen complex task type, no unacceptable loss across other family types (threshold to lock before test). Include confidence intervals across paired worlds/seeds, all seeds and regressions; mechanism evidence may be PASS while transfer remains FAIL/NOT_RUN. A changed vector, loss, retrieval hit, or a model self-description is never a behavioral pass.

## Resource notes
In this coding environment a read-only probe observed Python 3.12.16, Linux 6.18.64 x86_64, 9 visible logical CPUs; MemTotal 10,206,448 kB, MemAvailable 9,506,800 kB at observation. Not guaranteed per-agent allocation. Pin actual venv package versions from the executed model runtime per experiment; system python lacks at least one of torch/numpy/pytest versions queried together. Use the trained-model agent's dependency lock, actual resource readings and no-GPU records, not this probe as a training manifest. GPU capacity/timing remain NOT_RUN as no authorized GPU run. Any historical PS/dollar limits are not current usage permission.

