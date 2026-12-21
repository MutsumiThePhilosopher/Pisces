# Original specification review and authority check

This note records the original-text review, not a new acceptance or an assertion that production is complete. The H05 P0.1 preregistration was written after reading the actual supplied files. During prior P0 I read all six H03 route texts and both PS specifications; the initial P0.1 assignment included a full reread of H05 P0.1, H05 v1.0 and H02 v1.0. For this additional review I matched the byte hashes of the restored originals against the earlier source lock, reread the decisive interfaces/gate and scope sections, and cross-checked the existing traceability. No original was altered.

## Exact read scope and restored text identity

| Original | Complete text lines read, inclusive |
|---|---:|
| H05-P0.1 Learning Foundation v1.0 | 1–365 |
| H05 Neural Continuity v1.0 | 1–428 |
| H02 Endogenous Dynamics v1.0 | 1–389 |
| H03-alpha.1 | 1–76 |
| H03-alpha.2 | 1–72 |
| H03-alpha.3 | 1–65 |
| H03-alpha.4 | 1–76 |
| H03-beta | 1–80 |
| H03-v1.0 | 1–76 |
| H03 route README | 1–16 |
| Pisces original requirements v0.1, including PS-01–28 | 1–790 |
| Pisces requirements v0.2, including PS-01–28 | 1–732 |

Total 3,165 lines, 12 files. Earlier P0 and initial P0.1 read passes together constitute the full-text review; this additional review did not redundantly reread every line of the unchanged H03/PS files. Current local originals under `inputs/` and `inputs/h03-spec/` all match their exact SHA-256 entries in `source-lock.json`, independently rechecked 12/12. No private source/document contents or library identifiers copied into public deliverables. PS-01–28 functional requirements in v0.1/v0.2 are substantively identical except PS-19 resource cross-reference; v0.2 is the later scope.

P0 delivery manifest (386 content entries) had earlier been independently verified 386/386 by actual SHA-256 and sizes. Coordinator independently confirmed the P0 public branch at fixed requirement base 3757b43f4dc3c4eea0002fd7405b8069b7d7f1e4; I did not separately network-fetch it during the forbidden-network P0.1. Relevant H03 formal live acceptance and H04 standalone complete design remain unverified; do not infer them from prior source review.

## Requirements that must remain visible at final acceptance

- H05 §1, §3–4, §7. H01 traj/Journal is sole authoritative experience; H02 owns actual lifecycle/time/drive/load/activation/permissions; H03-alpha.3 sole workspace elects, alpha.4 owns local multicl ock and interruption, beta.1 optional mixed-recall and beta.3 existing model route. H05 neural outputs are local state/proposals, not second facts, global workspace, scheduler, daemon, permission or action subsystem. Existing Terra/Flash context and cache/authority retained. H04 remains provisional. These are in P01_INTERFACE_NOTE.md; no live integration is part of P0.1.
- H05 §5–6, §9; P0.1 §3–6. History-first, unseen future q, single persistent M and per-query scratch r, query-independent idle vs query-conditioned thought distinctly measured, elapsed separate from tick depth, actual loss to unfolded history and recurrence. Learned association from structured codec is acceptable narrowly; no explicit solver/history reverse ID lookup, hidden truth, or label inputs. Retain N01 true raw semantic/missingness limitations; N03 benefit, N04 silent later-task improvement, N05 directly effective B, N06 directly effective P and old retention, N07 genuinely unseen family, N08 action-conditional prediction and calibration as distinct goals. No gate benefit transfers automatically to another.
- P0.1 §4, §7, §12: independently locked train/dev/confirm, B0/B1/B2, learnable B3/B4/B5, multiquery vs one-query comparison, repeated queries not extra independent samples, adverse cases, fixed K/equal-compute, multiple seeds and world-paired intervals. Scope current G1/G2 result to 16 public IDs; independent audit in `review/INDEPENDENT_P01_G12.md` identifies duplicate content, fixed codebook, suffix-only interference and G0/G8 limits.
- H05 §9, P0.1 §9: strict actual sealed worker pre-history, post-restore-before-q, bounded numeric state and scratch, model/profile/schema hash, raw and native read/network/descriptor checks, negative cases, no history or API access, no hidden metadata. Trusted in-process results and real sealed subset are distinct. Full native preseal audit remains PARTIAL. H/N/P evidence modes retain separate grades.
- H02 §4–7, §9: local silent clock versus endogenous dynamics, measurement/estimate/target distinction, actual outcome-conditioned saturation/learning progress and explicit causal idle controls. Neural tick gains do not establish H02 motivation or autonomy; original N04 complete H02 comparison remains pending.
- H03-alpha.3/4, beta, v1.0: causal workspace usage not mere nominated text, competition/revision receipts, ongoing threads and authorized preemption, local computation across remote call, provenance and ownership, no change to operational permissions. N10–13 live/longitudinal acceptance remains NOT_RUN.
- PS-01–28: all 28 explicitly preserved in TRACEABILITY.csv, including PS13–18 social/other-specific/initiative/lasting concern and reduced dependence, PS21–28 world dynamics/surprise/mode/memory/workspace/internal costs/self-maintenance/boundary. The specialized H05 core focuses on PS04/06/08/09; true long-listening/nontext impressions, no-source coding, equal-resource text vs neural, real skill transfer and retention, sustained integrated cognition continue to require separate stringent experiments. PS-19/20 resource and reproduction are independent checks.
- H05 §8/10/12/13 and P0.1 §2/8/11/12: no alpha/beta or official identity, no real traj or account/API/GPU/network/expenditure; fixed original P0 results unchanged. Explicit CPU authorization scoped to 2 wall hours/4 core hours, memory/disk bounds, stop/checkpoint at first limit. Independent review observed ledger's binary byte limits vs conservative decimal prereg; final resource report should resolve discrepancy and use exact conservative cap. Models cannot substitute novelty or a shifted benchmark for PS acceptance; preserve all negative/NOT_RUN outcomes and honestly list unavailable capacity evidence. Return source, locks, training/compute logs, checkpoint schema, raw outcomes, hashes, independent audit and traceability. No automatic upstream publication or production use.

The source review supports the existing preregistered design; it does not establish completion of every test. No source reading itself converts a NOT_RUN into a PASS. No missing overarching interface constraint was identified in the preregistration; concrete unperformed checks described in prior independent audit remain open for reporting and future approval.
