# P0 baseline experiment, fixed before full training

Held-out test is sampled from disjoint world/source-name namespaces and disjoint visible
rule permutation sets; two-hop relation task never trained. All tasks return a label in
0..3. Training target appears only in trainer loss. Query sampled from a separate seed
stream after history generation; model is passed each event once. Evaluation computes
current query readout after a fixed number of no-input recurrent ticks. There is no
best-of-ticks oracle. Metrics: per-world accuracy, Brier, NLL, state/parameter capacity,
model hash, gradient norms, all individual predictions, paired same-query counterfactuals.

Default test seeds: three model seeds (11,23,47); same dataset across models (source/world
paired). Report all seeds, not best. Receiver is synthetic structured features only.
Main checkpoint protocol: full history consumed then 0/1/2/4/8 ticks. Train uniform
random tick budget independent of query/label. Transfer task is TWOHOP (queries
request 2 links, which never appear in train or validation). Complex accuracy criterion:
at least 5 percentage points mean fixed-tick improvement on unseen TWOHOP relative to
0-tick and equal-compute feedforward, directionally consistent across seeds, with other
held-out families not degrading >5 points on average. Otherwise FAIL/PARTIAL; no
optimization of criterion after test. Additional input-repeat diagnostic explicitly NOT
N-closed. The local num-truth evaluator never enters the core package.

Controls: zero state, shuffle coordinates, frozen after first four events, actual same
query on a different valid history (all observed state values cyclically changed), four
tick unchanged-versus-propagating state; true dynamic graph hidden states remain outside
model. Static average, stateless trained head, capacity matched GRU64/LSTM32 and
GRU no latent ticks + enlarged single feedforward head are trained independently. Head
width 804 produces analytical MAC approximately equal to GRU +4 ticks; measured latency
also reported. Parameter budgets differ across kinds (separate comparison). This is
an architecture control, not a claim of equal measured latency. All CPU; 1 thread/worker.
