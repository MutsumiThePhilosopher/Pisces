# P0.1 foundation development protocol (before any microbench)
First-level B0/B3/B4/B5 code; not formal confirmation or alpha. B1/B2,
closed isolation, outcome stats independent. Data codec/families from data fish.
G1/G2 criteria remain spec, no self-selected confirmation world IDs.
Trainer accepts train/dev only. Different models use same actual history seeds
for paired development. Fixed128 mode: 128 diagnostic training examples cycled;
evaluate fit on same samples with query-after-encode, separately from dev.
Online mode: fresh seed range per update (seed namespaces disjoint).
Query n=2–8 covers all entities before repetition; history first, batched independent queries.
No test-time answer injection or API; read_features uses current state/q only.

Initial microbench: one-thread, <=100 updates, B5 matrix 16×16 state 1024B + head
64, F02 2 entities, 32 worlds/batch, 4 queries per world; optional fixed128 diagnostic.
Repeat representative B4 GRU/LSTM only according to available aggregate budget.
No large training until root reviews microbench and locks stage/resource profile.
Batch and update counts logged, online train world IDs deterministic from step.
Dev sampled independently, 64 worlds per specified condition for micro diagnostics;
full development uses all predeclared F01/02/03/04 conditions. Confirm not consumed.

Matrix K/Q share a random dense trainable entity feature projection (not direct fixed
one-hot addressing). Learned full-event K/context, V projection, learned Q residual,
write gate and forget gate. Delta updates actual memory contents only. No symbolic
solver, vocabulary table, entity-address map, history object, metadata answer or
special task action. Persistence M dimension V×K, closed read is M@normalized(Q).
Fresh writes can overwrite similar keys; constrained matrix entries [-4,4].
No claim of semantic language understanding, long-term neural plasticity, CTM or
additional query-deliberation; baseline think identity, idle GRU/LSTM only actual
bounded zero-input step. Clock encoded separately as normalized external elapsed
not repeated observations; not trained for G5. Matrix/static/none idle freeze by design.

Resources separately report state bytes, scratch bytes, slow parameter count, wall,
CPU, RSS; initial GRU64 256B, LSTM32 256B, static64 260B, stateless 0,
matrix16×16 1024B; future compare GRU256/LSTM128 vs matrix state budget if approved.
Per-update data hashes sampled at reports, gradient norms by parameters and historical
positions; actual outputs and strata, B1 recency, zero, prefix freeze, matrix read-disabled,
paired valid counterfactual. Save numeric Adam + weights, step, file SHA; resume
recreates stream exactly using deterministic step-based worlds. No pickle.
