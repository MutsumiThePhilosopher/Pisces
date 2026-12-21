# Pisces H05-P0: Neural Continuity Research Harness

**Isolated CPU research, not an installed component of Pisces.** Reference checkout: `codex/h03-alpha.2` at `a1561f2649b6d1c9b2f446622ceeacb0b87bfc51`. Separate branch/worktree `owl/h05-p0`, no change to existing identity, H03 scheduler, Journal, world facts, actual model APIs, context capacity, messages or permissions. H02/H03 integration stays design-only. No GPU, RunPod or API expense. No automatic H05-alpha/beta.

This directory contains four independent research lines. Their evidence levels differ: the baseline and established closed process exercise the common research API; CTM is a reduced upstream reproduction with raw input continuously accessible; CMM/Plastic experiments are custom small-scale upstream-cell probes, not the original tasks. Nothing here proves real-world Pisces cognition or full PS-06/08/09.

## Environment and reproduction

Executed Python 3.12.16 on Linux x86_64, PyTorch 2.9.1+cpu, NumPy 2.3.5; actual locks and model/data hashes are in each subdirectory. Use a disposable CPU-only virtual environment. The aggregate tested dependency manifest is `package_meta/environment-lock.json`; the deliverable CPU dependency list is `package_meta/requirements-cpu.txt`. `libseccomp.so.2` on Linux is required for closed-worker kernel enforcement; if unavailable, stop the strict test rather than degrade silently. The upstream CMM full environment differs (Python>=3.13, torch>=2.6,<2.7); the actual mechanism probes used the recorded CPU environment, not full original dependencies. Install only reviewed pinned dependencies; do not fetch model weights, start a remote service or use credentials. Dependency fetching and the two explicitly referenced public-source retrievals are build preparation, not part of closed evaluation; no network needed after those assets are staged.

From **this experiment directory** (containing baselines/, harness/, upstream_ctm/, upstream_memory/, spec/), use an existing matching CPU environment or create one:

```sh
python3 -m venv .venv
# Preparation only; official CPU wheel index, no GPU wheel.
.venv/bin/python -m pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r package_meta/requirements-cpu.txt
export PYTHON="$(realpath .venv/bin/python)"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

For exact comparison run each suite in a new disposable directory to retain supplied original raw results; some scripts have fixed output locations such as `results/` or `confirm/`. Do not overwrite the supplied evidence. Below `$PYTHON` denotes an absolute path to the actual selected CPU venv. Run independent processes in limited parallelism (observed host was not exclusive); use one or two CPU threads per process.

## 1. Shared baseline experiments
```sh
cd baselines
"$PYTHON" run.py --out results --seeds 11 23 47 --kinds gru lstm static stateless gru_ff4 \
  --epochs 18 --batch 64 --train-n 384 --valid-n 64 --test-n 128 --length 18 --threads 1
"$PYTHON" supplemental.py
"$PYTHON" summarize.py
"$PYTHON" diagnose.py
"$PYTHON" -m unittest -v test_baselines
cd ..
```
The main test has 512 worlds (128 × delay/relation/dynamic/twohop); distinct train/validation/test world and rule namespaces, TWOHOP not trained. Labels are trainer/evaluator-only; 41-dimensional symbolic codec, randomized strings are hashed into known noncolliding buckets. This is not a general semantic encoder. Model output is four-class local structured readout. Main protocol `baselines/PREREG.md`; independent easier diagnosis `DIAG_PREREG.md`, not replacement performance. `results/<kind>-s<seed>.json` stores metrics and every case prediction, `.npz` stores numeric model weights without pickle. `results/manifest.json` records split seeds and hashes, `data_and_code_lock.json` core/code and manifest hashes, `supplemental.json` fixed external elapsed and interference controls.

## 2. Closed research boundary
```sh
(cd harness && "$PYTHON" -m unittest discover -s tests -v)
"$PYTHON" harness/run_closed.py --max-cases 12 --results harness/results
"$PYTHON" harness/run_pairs.py
```
`harness/harness.py` exports ResearchSession.initialize / observe / advance / readout / feedback / checkpoint / restore_verified. For N-closed, call `prepare_closed(ticks=...,elapsed=...)` **before history generation** and then `closed_readout(lambda: ...)`. The callback runs only after numeric state has been restored in a sealed fresh worker. The H-mixed test uses explicitly supplied allowed feature vectors; there is no network/API adapter. State serialization uses finite numeric arrays, model/scope checks, watermark/tick, cap and digest.

```python
# Example API shape, run from suite root with harness added to PYTHONPATH.
from harness import ResearchSession
import numpy as np
s = ResearchSession(core_path="baselines/core.py",
                    model_path="baselines/results/gru-s11.npz",
                    mode="N-closed", scope="fictional-example",
                    max_state_bytes=256, query_width=41, classes=4).initialize()
s.prepare_closed(ticks=4, elapsed=4)
# Generate authorized synthetic history only after worker seal; no query here.
for event in history_features:  # evaluator creates these, no future query/answer
    s.observe(np.asarray(event, dtype=np.float32))
report = s.closed_readout(make_current_query, ticks=4, elapsed=4)
```
Illustrative snippet requires caller-provided evaluator `history_features` and `make_current_query`, not a turnkey blind experiment. Use packaged actual batch/review evidence and tests for reproduction. The worker loads reviewed pinned code and parameters before final seal; kernel TSYNC allowlist and native EPERM probes block opening file/socket/dup after seal. Clean env, descriptors, staged approved deps; Python startup audit is not comprehensive native pre-seal audit. Keep N09 mechanism and strict end-to-end proof separate. See `review/INDEPENDENT_REVIEW.md`, canary tests, `harness/results/manifest.json` (12/12 boundary checks, 5/12 classifications) and `harness/pairs/manifest.json` (3 pairs, six independent workers, both predictions correct for 2/3); actual raw closed logs retained. Independent bootstrap correction does not prove arbitrary untrusted native library startup. No production facts accessed.

## 3. CTM upstream parity
```sh
cd upstream_ctm
# Minimal permitted upstream source archive is included; verify exact hashes.
sh bootstrap_upstream.sh
for seed in 0 1 2; do
  for setting in "ctm 32" "lstm 34" "ff 32" "ff 132"; do
    set -- $setting
    "$PYTHON" run_parity.py --model "$1" --width "$2" --seed "$seed" \
      --steps 350 --ticks 8 --length 16 --batch 32 --lr 0.002 --out "results/${1}_${2}_s${seed}.json"
  done
done
"$PYTHON" summarize.py results
"$PYTHON" verify_raw.py results
# Exploratory budget extension, same data already inspected in 350-step experiment:
# same command with --steps 1200 and --out results_1200/<variant>.json
cd ..
```
Official CTM / LSTM and parity loss; pinned upstream commit in `PREREGISTRATION.md` and source digest list. Reduced length16/D32/ticks8 vs paper length64/D1024/ticks up to100, 200k steps and H100. Original stimulus bits remain visible at each tick, invalid as N-closed claim. CTM and LSTM use different official loss; feedforward control matched either profile-counted FLOPs or parameter count, not both. Separate 1200-step exploratory runs reuse inspected split and cannot replace the registered 350-step gate. Raw finite per-tick readout, failure exemplars, profiler estimates and numeric weights retained.

## 4. CMM/Plastic upstream-cell probes
```sh
cd upstream_memory
# Upstream repositories lacked a license file at pinned commits; not redistributed.
# Fetch exact public source, once, before isolated experiment:
bash fetch_upstream.sh
# PYTHON is absolute, exported above.
bash run_probes.sh
# This reruns the initial 240-step exploration only.
# Completed confirmation protocol is separate:
bash confirm.sh
"$PYTHON" summarize.py raw --out exploratory_summary.json
"$PYTHON" summarize.py confirm --out confirmation_summary.json
bash run_snapshot.sh
cd ..
```
Read `UPSTREAM_LOCK.md` for exact upstream commits, dependency locks, code/paper paths and resource limitations; `CONFIRMATION_PRE_REGISTRATION.md` for separately designated seed and data namespaces. `raw/` initial 15 groups, two extra smoke records explicitly excluded from 15-group means. `confirm/` confirmation completed 15 groups and is reported separately; no averaging across experiment stages. The probe runs actual unmodified upstream cells with a custom task/head and intervention hooks. There is a separate model-state cross-process restore test; its records don't automatically prove all variants satisfy N-closed. CMM initial state byte-matched comparator CTM ext; Plastic extended and base comparisons have different parameter budgets, state bytes and costs reported in JSON. Upstream source not copied into research deliverable where licensing isn't clear.

## Evidence and statuses
Published research source contains the scripts and available public artifacts; the complete raw per-run JSON/NPZ and logs are retained separately in the private evidence package. The source tree and aggregate summaries are intentionally distinct from the full raw evidence packet. Use the package or recreate from scripts; public code publication is not proof the full raw evidence is embedded in Git. Read `spec/traceability.csv` (60 rows, 57 original freeze rows plus three explicit advanced-mechanism and bootstrap sub-gates in `spec/traceability-initial.csv`) and `spec/recommendation.md` for scope and conclusions. `spec/integration-design.md` is a future interface plan only. Report IDs use PASS/PARTIAL/FAIL/NOT_RUN, distinguish narrow validated engineering mechanism from whole PS capabilities. Reproducible negative findings are meaningful P0 deliverables, not a reason to promote architecture. Actual state and gradient traces are preserved; independent audit notes remain alongside measurements.

P0 can be retrained and analyzed with fixed controls. User authorization is required before any production integration, GPU, API, official identity or H05 stage advancement.


## Repository publication boundary
This branch contains reproducible research code, pinned public source references, pre-registrations, summaries and traceability only. Full checkpoints, per-case evidence, raw audit events and private original document references are provided separately to the operator; rerun the above commands in a disposable worktree to regenerate all results. No production package was changed.
