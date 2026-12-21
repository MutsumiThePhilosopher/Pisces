# Pisces H05-P0 · CPU baselines (offline only, v1)
This directory is a frozen research artifact, not a runtime patch. It has no H03 scheduler,
Journal writer, external connection, API key, action or identity. The surrounding P0
harness supplies separate H-mixed and N-closed execution boundaries. This baseline
uses synthetic structured data, not production traj/Journal or semantic embeddings.

## Reproduction
Tested CPU PyTorch 2.9.1+cpu, Python 3.12.16, NumPy 2.3.5 (manifest exact import versions).
Use the pinned shared research venv, or install matching CPU wheels in an isolated local venv
before running. No GPU or remote inference. One CPU thread per run:

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python run.py --out results
    python supplemental.py
    python summarize.py
    python -m unittest -v test_baselines.py
    python diagnose.py

Run from this directory. Preserve released raw result directory; to independently reproduce
use a clean copy of the experiment directory. Main and diagnostic tests store artifacts
separately; no results are overwritten by the diagnostic.
PREREG.md is the lock before the initial full study. DIAG_PREREG.md locks the
separate two-entity study before its execution. results/manifest.json records dataset
digests, source namespaces, training settings, output targets, device/runtime versions.
results/data_and_code_lock.json contains hash of actual data/core/training schema plus
exact rule split. All 15 trained checkpoints NPZ and seed-wise JSON output; hashes,
individual predictions/gold probabilities, first-step parameter gradients and post-training
per-event gradient norms, accuracy/Brier/NLL; all epochs, training duration, max RSS,
actual inference latency, analytical MACs, byte capacities and all ablations. The main
test has 128 worlds/family, 512 total independently scored cases per seed. No oracle
best-tick accuracy. results/SUMMARY.md, accuracy_per_seed.csv,
paired_comparisons.json and supplemental.json are the human-readable/secondary views.

## Boundary and interface
schema.py alone defines 41 input floats, 4-class logits; SHA256 name bucket is a public
deterministic feature, not a per-world history ID map. No text encoder or solver
within the core. data.py is an environment and evaluator, never imported by
closed worker. It separately returns public events and evaluator truth. A query sampler
uses independent entropy after history generation, and model sees each event once before
current query. Raw visible source text is generated for provenance by the environment;
event slots are structured features, not natural-language parsing. Split namespaces,
random names, paraphrase templates and visible rule permutations are disjoint. The explicit
structured format is a limitation and N01 only partial; testing new lexical language
understanding requires a real encoder. Main twohop task withheld during training, but
the hop2 one-hot input is also unseen: poor extrapolation measured, not broad proof
of compositional transfer. Transfer results on the 83 distinct-target worlds are given.

core.py exposes:
- load_core(path) only validated numeric NPZ, no pickle or executable state;
- initialize(model_version=None,scope=None,seed=0,batch=1) returns h and optional c/n;
- observe(state,x) receives one visible event;
- advance(state,elapsed_active_time,tick_budget) receives explicit no-event + elapsed bucket;
- readout(state,q) returns current query logits as NumPy;
- feedback(state,x) visible verified feedback as same update (no label/answer parameter);
- checkpoint(state) numeric float32 dictionary, restore(arrays) exact keys/dtype/shape/finite checks.

Weights never change at inference. State is per call and passed explicitly. No event text,
history list, ID dictionary or generator reference lives in the core. The user-facing
six-method API maps directly to training steps; checkpoint ownership/version/watermark,
permission and read-set enforcement are separate responsibilities of the enclosing harness.
The returned state includes no version metadata itself; model/scope are fixed by harness.
A truly stateless control retains a constant allocated zero tensor to match head dimensions;
its information-bearing state is zero. Static baseline retains a fixed sum vector + scalar
count (mean pooling). Neither static nor stateless consumes tick. Plain GRU/LSTM train
on a randomly preselected number of no-event updates, actual event gradients span history.
GRU+FF4 uses no endogenous tick and one widened feedforward readout, matched approximately
to analytical 4-tick GRU operation count; it has more parameters. GRU64/LSTM32 both occupy
256B state (different parameters and costs). We do not treat these as simultaneous capacity,
parameter AND measured latency matches. No learned long-term matrix or plastic weight baseline
in this subdirectory; upstream probes handle separate tests.

## Evidence and limits
Main outcomes, not selected best case: GRU one-hop relation 35.42→41.41% (0→4 no-input ticks)
on unseen worlds of a trained task family, paired bootstrap 95% [0.00,11.73] percentage point
range. Strictly withheld twohop 38.54→40.10%; on 83 distinguishing worlds 32.13→31.73%.
Static pool twohop 40.62%, LSTM 42.71→42.71%. Four-class dynamic rule/action result approximately
chance (GRU 22.66% at 4, LSTM 20.57%). Main preregistered multi-step improvement FAIL.
No declared PS-06 pass. Core advance time buckets use integer/clamped per-tick dt, so main
tick differences also alter elapsed; secondary fixed elapsed=4 controls disclose this
approximation rather than claiming independently verified physical clock dynamics.

Counterfactual same-query, two distinct valid histories: GRU both-correct 16.47%, LSTM 20.12%,
stateless 0%; full state shifts predictions on ~68%, but not always correctly. Earliest visible
event nonzero task gradient supports genuine end-to-end update, not successful general memory.
GRU delay accuracy 44.01%, zero-state 23.70%; adding 32 irrelevant facts reduces it to 21.88%.
No robust interference resistance. Checkpoint round-trip exact across all trained models.
Separate larger simpler diagnostic uses new split/world/seed streams, two entities, 4096
training worlds ×50 epochs: fixed0 accuracy 52.93/58.79/53.52%, zero 25.59/26.76/29.10%,
all three seeds and 70% diagnostic binding threshold FAIL; demonstrates limited learned causal
history dependence, not reliable general memory. Diagnostic does not change main results.

N01 PARTIAL structured codec distinguishes fields but no learned language/negation.
N02 PARTIAL same query and causal state interventions, exact checkpoint, low accuracy.
N03 FAIL prereg gain; fixed-clock secondary analysis.
N04 PARTIAL no-input state evolution, frozen/clock-only controls, low useful transfer; H02-only
control not run (no formal H02 baseline here), no claim of continuous physical time.
N05 NOT_RUN for long-term matrix, interference/restore probes conducted as baseline evidence.
N06 NOT_RUN for fast weights; fixed-weight hidden updates only.
N07 PARTIAL one held-out family and source/rule separation, no broad transfer claim.
N08 PARTIAL/FAIL: actual Brier/NLL and action prediction, poor accuracy, no multistep dynamics,
no explicit unknown/reject calibration.
N09 separate closed process required; no enforcement claim solely from model/zero API design.
N10–N13 formal integration, true API cost/real-world behavior, long lived identity/lineage
not run in this baseline. P0 only. Do not enable alpha/beta from this result.
