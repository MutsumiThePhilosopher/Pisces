# Composite role/context write, final independent confirmation
This fresh stage is distinct from the earlier D01 repair failure and original G35 failure. Six fixed checkpoints, each 4k updates under matched role/state vs role/x-only, three seeds11/23/47. Registry `prereg/composite_d01_freeze.json` SHA 28eb63195f4096fac813e549411de89ac05a5050331779244f88e41aa59b1b4c; all weights and source digests independently verified. New seed commitment 3bdc7523cfc761c29ff2185a1602aedfa05cdb0cf60ef353359bc666776a748f. 512 independent worlds per condition/seed, 17 conditions (D01, 3 mixed retention and 13 G12); common world pairing across seeds/conditions/variants where meaningful. All encodings before future questions; B2 visible oracle verification; actual context read zero, x-only, cross-history swapped context. G1/G2 original gates unchanged, D01 all three each ≥85% and useful ≥5pp causal gain, mixed postLINK ≥85% every seed. Full raw gzip and SHA index retained `results/confirm_composite_d01/RAW_SHA256SUMS`; summary SHA 6d32a8e3ba6ca673761399c01cf0acd6fdd4a4fccdc96bf20c5d7524daf31e69.

| Metric | State conditioned role+context | matched x-only |
|---|---:|---:|
| Full D01 |99.674%|49.626%|
| Changed-only (1053 queries, 512 initial worlds)|99.565%|22.875%|
| Acted (1386 queries)|99.528%|25.342%|
| Untouched (662 queries)|100%|100%|

All-seed full state accuracy99.512/99.902/99.609%; changed99.364/99.883/99.448%. Full difference +50.049pp paired CI[48.486,51.644], changed difference +76.690pp CI[74.492,78.799]. Actual context-zero loss51.432pp, CI[49.837,53.060]; swap loss49.740pp CI[48.177,51.351]; changed obsolete initial answer0.190%. Actual changed/acted targets—not memorizing initial attributes—drive benefit. Basic G1/G2 retention near100%; F04-32 distorted memory99.919% (F04-0 all100%), 8-entity OOD100%.

Mixed retention independently replayed from same histories prefix vs after inserted records, same queries and unchanged oracle labels:
- F05 VALUE-after-LINK: 99.837% (99.805/99.805/99.902), x-only average99.674%, no seed falls below85% or loses >5pp vs control.
- VALUE-after-RULE: 99.984%; RULE-after-TRANSITION99.935%.
- Full per-seed before/after/both-correct and delta CIs in summary.

**G1 PASS / G2 PASS / local D01 PASS / MIXED PASS.** Signed exact gate evidence at `results/confirm_composite_d01/gate-seed{11,23,47}.json`; only supports authorized resource-limited subsequent query feasibility, not G3/G4 or PS claims. User's original nontext cognition requirements remain only partial: synthetic structured input, limited observed state transitions, no demonstrated broad composition or unseen task transfer. Prior 2k repair failed third seed and mixed retention; 4k combined role/context + curriculum change not isolated against all alternative training budgets. Equal-MAC/state-geometry state-vs-x-only is the clean causal comparison; cross-run combined repair improvement cannot be uniquely attributed to architecture alone.

Representative strict isolation: all three exact paired candidates 12/12 boundary PASS, no rejected worlds, 9/12 behavior correct. All state-conditioned branches correct for actual changed and untouched, all x-only controls wrong for changed but correct untouched. Fixed one representative shared-world per training seed (not three independent world draws); not sample-size gate evidence. None of the workers receives future query before all snapshots are restored. Native parity checks passed. Persistent1024 B, upper declared active2708 B. Raw evidence under `results/sealed-composite-d01-s*/`; strict boundary gate separate from 512-world trusted batch.
