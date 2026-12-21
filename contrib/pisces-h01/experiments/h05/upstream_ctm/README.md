# Pisces H05-P0 / upstream CTM research
**Status:** exact upstream-source smoke PASS; reduced original-task reproduction executed; proposed complex-task extra-computation gate FAIL in preregistered CPU experiment. Official full-scale reproduction, Pisces integration and strict N-closed acceptance NOT_RUN.

## Source and experiment identity
- [Sakana AI Continuous Thought Machines technical report, v1](https://arxiv.org/html/2505.05522v1) §2 (architecture/loss), §8 and Appendix G (parity).
- [Official repository pinned commit](https://github.com/SakanaAI/continuous-thought-machines/tree/4a6c9c3a7fb5dc4bca6381cc7883a3b9252c6466), tree 6478f204124fae127c56a9ebe5a95ccc846a5fe2. Cloned directly and verified clean. The official source is Apache-2.0; LICENSE included in upstream-source-minimal.tar.gz. upstream_source_sha256.txt verifies every file.
- Original models/ctm.py, models/lstm.py, models/modules.py, models/utils.py and utils/losses.py are used unmodified. Original training and data scripts archived for reference. Our lightweight trainer calls upstream CTM and parity_loss, implements identical parity labels vectorized (no installed vision dataset dependencies), and invokes original LSTM with final-step CE as described in paper. Repository parity_loss(...,use_most_certain=False) still averages min/selected final CE, while paper says final CE; our LSTM follows paper.
- Full official experiment: length64, CTM D1024/input512, 8 heads, semi-dense synchronization selection32/32, T1–100, M1–50, batch64, AdamW LR1e-4, warmup500/cosine, 200k steps on one H100 GPU. Full paper results NOT_RUN. Appendix G specifies NLM hidden4; repository default script uses16. Our reduced version uses paper's 4.
- Input vector consists of ±1, classifier must output cumulative parity at each position. CTM uses per-neuron temporal models, rolling activation trace, pairwise synchronization and learned attention across internal ticks. Labels computed by prefix count of negative symbols mod2 in trainer only. Model sees complete vector; its KV remains available at every tick as in original task, not history removal. No future/answer or partition IDs are passed into forward.

## Reproduce (CPU)
In a CPU Python3.12 venv:
    python -m pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements-ctm-cpu.txt
    ./bootstrap_upstream.sh
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python run_parity.py --model ctm --seed 9 --steps 2 --out smoke/ctm.json
    ./run_all.sh 350 results
    python summarize.py results
    python verify_raw.py results
Optional exploratory fixed-budget sweep (not independent blind):
    ./run_all.sh 1200 results_1200
    python summarize.py results_1200
    python verify_raw.py results_1200

The archived minimal upstream subset removes examples/assets/unneeded tasks only; no modified model source. Full checkout used in actual runs; portable source-only path tested in portable_smoke.log. HF_HUB_OFFLINE=1, HF_HUB_DISABLE_TELEMETRY=1, CUDA_VISIBLE_DEVICES=""; CPU PyTorch 2.9.1+cpu, Python3.12.16, NumPy2.3.5, huggingface-hub0.35.3. No online models or downloaded weights. These are env controls, not an OS-level N-closed network sandbox.

## Preregistered protocol
PREREGISTRATION.md fixed before main training. Train seeds 0,1,2 and identical deterministic split. Length16, T8, D32,input16,M4,NLM hidden4,two heads,12 action/output selected neurons, sync dimension78 each. Batch32,350 steps,LR.002,AdamW,clip10. IID heldout test512/validation512; extreme OOD274 sequences (<=2 or >=14 negative signs), disjoint train/test/val. Train64238; model input vector only, IDs excluded. No unseen task family transfer in this specific task. Separate suite addresses transfer.

Nonrecurrent MLP receives identical full-vector information; eight untied residual layers, width32 (parameter match) or width132 (profile-counted FLOPs match); official LSTM with same attention/8 ticks width34 for parameter match. Equal optimizer updates and input seeds. Parameter, operation-count and latency matching differ. FLOPs measured for ops recognized by PyTorch CPU profiler, not complete FLOPs; compare measured latency too. Wall inference latency after warmup, batch32, 10 forwards, shared host one thread/model. Training time excludes evaluation; peak RSS includes Python/PyTorch/diagnostics.

### Actual350-step results, three seeds (mean ± sample SD)
| Model | parameters | counted FLOPs/batch32 | train sec | inference ms/batch32 | peak RSS KiB | test elements | tail half | exact sequence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| official CTM reduced |10,382|9,385,744|6.88±0.10|6.68±0.78|414,847|59.49±1.36%|49.86±0.68%|0%|
| official LSTM reduced |10,292|5,839,056|4.03±0.26|3.55±0.22|407,567|59.93±0.84%|49.83±0.93%|0%|
| FF32 parameter-match |10,048|630,784|0.63±0.10|0.144±0.012|378,336|62.59±0.18%|49.89±0.43%|0%|
| FF132 FLOP-match |146,948|9,360,384|0.94±0.05|0.357±0.148|381,132|65.83±0.12%|50.06±0.14%|0%|

- **All-position fixed CTM ticks1–8:** 52.53,57.04,58.68,58.81,59.64,60.42,60.45,59.49%. Last vs first +6.96pp (all three seeds gain), last worse than tick7.
- **Complex tail (positions9–16): last-vs-first seed gains −0.20,+0.59,−2.17pp**, mean −0.59pp, fails preregistered +5pp gate. Whole sequence correct0/512 each seed. CTM position1–4=97.66,99.74,91.86,64.71%; later positions roughly chance. FF132 learns first five positions nearly perfectly, still fails tail.
- Freeze all recurrent trace, postactivation and synchronization statistics after tick1, compute and discard later updates: final 52.53%. Swap complete previous state across adjacent examples at tick3 while leaving current input KV unchanged: 55.15%. Intact final59.49%. Real causal readout signal for static input recurrence, not historical memory. Evaluation wrapper identity must match native upstream every batch before interventions; all checks passed. Most-certain choice uses full executed budget and actual confidence, never oracle truth; no early-stop claim.
- Extreme OOD CTM 60.14±1.49%, tail48.84%, exact0%; FF132 65.15±2.37%, tail48.95%, exact0.24%. Exact final answers, including failures, retained.
- results/*_predictions.npz stores per-example logits for all ticks, evaluation targets and IDs (offline scoring only); CTM freeze/swap and confidence where possible. All12 checkpoints restored from safe numeric NPZ with allow_pickle=False, strict state_dict, full recomputation matched original aggregate/intervention scores. verify_raw.log confirms.

## State, gradient, resources and limits
- Per-sample recurrent CTM state: 32x4 trace +32 activation +4x78 synchronization stats =472 FP32 =1,888B. Current static KV adds16x16 FP32=1,024B (raw input64B, cached feature/other temporary tensors additional). This is not N-closed; official forward resets each call. Weight NPZ stores typed model tensors and integer buffers, no episode history; not persistent event-state snapshot.
- First-step gradient norms documented per seed: actual task loss flows through synapse linear, NLM/trace_processor and sync decay. Trainability alone not reasoning proof.
- CPU, one thread/model, peak observed per-run RSS ~406MiB. Full paper CTM5M+ params, 12.8M training examples/config; 11,200 sample updates per seed in main experiment. Paper resource one H100, 200k steps, multiple seeds; actual peak device memory/training wall time NOT_MEASURED, later GPU microbatch experiment only with approval. No extrapolation from CPU to H100. No GPU requested/used or paid remote services.
- N03 mechanistic effect PARTIAL, complex gain FAIL; N07 OOD/heldout sequence PARTIAL, unseen task family NOT_RUN. N01 semantic encoding/N02 history/N04 silent-time task-relevant N05 matrix/N06 fast weights/N08 calibrated prediction/N09 OS N-closed/N10 H03 mixed/N11 online cost/N12 failure isolation/N13 long-term adaptation NOT_RUN in this upstream probe. PS06/08/09 not passed and no formal identity or authority modified.

## Recommendation
Do not make CTM the default H05 core on this evidence. Reduced upstream CTM trains, uses additional static-input ticks for shallow prefixes and loses accuracy under actual state interventions, but fails the preregistered long-tail threshold and loses to parameter-matched FF32 and near FLOP-matched FF132. Official full-scale paper results are neither replicated nor refuted by this budget. Keep simpler recurrent/vector baseline for P0 and only consider CTM alpha if separately controlled historical state and multi-task extra-computation benefits are later demonstrated. Additional training-budget sweep is exploratory, not independent validation.

## Exploratory 1,200-step budget extension (same fixed test), completed
Registered separately in EXPLORATORY_EXTENSION.md after first experiment. All four variants and seeds repeated from scratch (38,400 sampled training examples per seed), all settings except step count unchanged. Test set was observed in first experiment, so results below are diagnostic, not new independent blind verification.

| Variant | mean final accuracy | mean tail | exact sequence | train seconds/seed (mean) |
|---|---:|---:|---:|---:|
| CTM |64.28±1.51%|49.10±0.51%|0.065%|24.02|
| LSTM |63.98±0.95%|50.16±0.39%|0.130%|13.76|
| FF32 |69.80±1.48%|49.33±0.60%|0.065%|1.96|
| FF132 |75.91±2.31%|52.24±4.22%|0.716%|2.92|

CTM last-first on complex tail: seeds0/1/2 = −1.07,−0.56,−2.81pp (mean −1.48pp); each negative. Overall last-first +6.77pp mean. Rapid progress in shallow positions does not generalize across remaining positions. The larger-budget diagnostic strengthens the negative practical recommendation for this reduced CTM, but does not prove other CTM architecture scales or tasks fail. All twelve extension checkpoints and metrics retained in results_1200/, logs_1200/; no failed seed dropped.

Tests: test_parity.py independently verifies known hand-computed parity labels, full disjoint input partitions, original forward/intervention identity, and freeze readout exactly repeats initial tick. 3/3 unittest passed. Ruff E9,F63,F7,F82 passed, ast-grep found no torch.cuda or hf_hub_download calls in local trainer/scoring code. See test_parity.log.
Extension verification: verify_raw_1200.log confirms 12/12 numeric checkpoints, recomputed aggregated/intervention scores and per-example prediction arrays. Total 24 actual trained runs and 24 checkpoint score verifications, plus 3 independent tests and smoke.
