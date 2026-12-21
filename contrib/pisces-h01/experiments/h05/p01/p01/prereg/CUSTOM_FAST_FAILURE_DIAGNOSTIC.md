# Development-only failure localization plan
 
Observed first seed fast weight, 100→2000 steps: old association d8 after-support 27.73→85.55%, old before-support 96.88→100%; new binding 61.33→85.55%, old retention still -14.45pp at 2k. Affine unseen action 7.03→9.38% (<12.5% chance), although seen support actions reach82.03%. Other fixed cohort seeds and equal-byte comparator still running; do not generalize this one dev run or modify the current preregistered architecture. No blind data viewed.
 
Hypotheses (not facts yet):
1. Actual delta-P writes correct new key residual but also affect old representations when normalized context-action keys are correlated. The old-before versus old-after gap is consistent with overlap or forget-gate drift. Measure key cosine same context/same action vs different context/same action and versus different action, projections of ΔP onto old query keys, old-correct retention, write gates, forget gates, and real distractor/unrelated-rule writes on fixed dev worlds. A source-level rule does not prove why performance declines.
2. The same representation must balance separable random association keys (favor low interference) and affine rule generalization (needs useful relationships across actions). Training may learn retrieval for observed actions but not arithmetic latent inference; evaluate seen/new-unseen separately to isolate this. No rule solver permitted in model.
 
Prepared read-only diagnostic entrypoint:
    python -m p01.eval.diagnose_custom_fast --checkpoint p01/results/custom_adaptation/final_fast_617 --out p01/results/custom_adaptation/diagnostic_fast_617.json
 
It uses fixed dev seed/visible inputs only, hashes slow weights before/after, and traces actual trained learned keys/gates. Run under root CPU lease after fixed cohort ends. No optimizer.
 
If the locked independent result fails and operator authorizes another round, candidate hypothesis to evaluate on NEW dev and subsequent new blind set: factorize context/action dense learned key features (shared trainable context/action projections and tensor product at identical state capacity) to reduce cross-context key overlap. No fixed identity address; keep same P, visible codec, learned delta rule and comparable controls. Evaluate effect on old retention/novel binding/affine unseen together; if association improves while unseen reasoning remains poor, treat as separate mechanisms. Extra supervised old retention weight can be tested separately, not simultaneously hide source of improvement. Increasing 2k→10k at same architecture is a separate training-scale diagnostic, not evidence for factorization. Do not train a sequence of variants against the same confirm set.
