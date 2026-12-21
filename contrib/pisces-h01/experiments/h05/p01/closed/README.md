# P0.1 sealed numerical research lane

Derived independently from P0 fixed commit 3757b43f4dc3c4eea0002fd7405b8069b7d7f1e4, exact source in parent's immutable P0 input area. P0 files were not edited; six P0 harness source hashes matched its SUMMARY and all five old P0 infrastructure tests passed. This directory is an isolated P0.1 implementation, not a runtime or live Pisces change.

## Reproduce

From this directory, local Python3.12 with NumPy2.3.5, libseccomp.so.2:
```sh
OPENBLAS_NUM_THREADS=1 python -B -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 python -B verify_matrix_parity.py
```

9 tests cover: true sealed question/idle sequence and 0-step readout; repeated/out-of-order/missing event sequence with transaction-like reject; invalid checkpoint model/scope/profile/schema/hash/watermark/NaN; worker itself rejects incorrect checkpoint before callback creates question; oversized state or query scratch; undeclared numeric persistent or query fields; mutation of protected history during think; nonfinite event/update/query; forbidden Python bootstrap history read and postseal file read; A/B/A contamination canary with one fresh process per query. Native open/socket/dup probes run in all positive actual worker cases. Fixtures are explicitly not learned models.

For learned B5 root matrix model (three exact frozen seed paths in prereg/numpy_B5_freeze.json), independent reviewer receives confirmation seed privately and calls:
```sh
printf '%s\n' "$SEED" | OPENBLAS_NUM_THREADS=1 python -B run_closed.py \
  --core matrix_adapter.py --model ../results/numpy_backup/online-s11/step-2000.npz \
  --dependency ../numpy_backup/matrix.py --dependency ../p01_schema.py \
  --results ../results/sealed-g12-s11 --seed-stdin --namespace confirm \
  --confirm-commitment "$COMMITMENT" --plan g12 --max-state-bytes 1024 --max-active-bytes 4096
```
Repeat fixed model seeds 23,47; pair uses same options but run_pair.py, omitting --plan and separate results directory. Confirm mode outputs seed/history/question/world commitments, not private seed/derived seed values; reviewer releases seed only when allowed. Diagnostic uses --namespace diagnostic and public seed118133; --plan advanced is three untrained-family representative samples for B5, not G3/G4 confirm. Exact plan is locked in PREREG_STRICT.md. Each result directory must be new to prevent silent overwrite.

Torch smoke uses explicitly approved installed runtime root `--runtime-path /tmp/p01-deps` (CPU 2.9.1). Stage fixed core/declared dependencies only; import path is added explicitly despite isolated Python -I. Installed dependency metadata RECORD/METADATA hashes are checked and bound to the profile; actual wheel integrity is separately governed by root package lock, **not** independently verified by metadata digest. General local package root only accepted when it contains installed-package metadata and caller explicitly supplies path.

## Protocol / accounting

Parent prepare_closed creates a fresh process *before* generating a synthetic world. Boot static core/slow weights and declared source dependencies fixed by hashes; no world, history, labels, evaluator modules or credential environment. Kernel startup network guard, Python startup file allowlist with trusted interpreter/package files; warmup public zero query only. Full process-wide native seccomp deny-default after bootstrap; native syscall probes verify EPERM. Original P0 native filter source byte-identical (seal.py). Strict worker stage acknowledges sealed; parent consumes explicit monotone sequence event_seq, validates state updates before committing. Snapshot numeric v2 binds slow weights, model implementation+dependencies+protocol, runtime lock (if applicable), scope, schema, watermark, logical tick, SHA; safe numeric keys/shapes/dtypes finite and bounded. Actual state fields checked against numeric export before acknowledging restore, and after any no-query idle tick. No query generated until worker's restore & idle acknowledged. Query clock separately fixed from no-query idle elapsed and tick count. Core receives only current q, begin_query then K calls to think, then one fixed readout. No query is returned to parent state; each query has fresh worker. Pair uses both workers staged+acknowledged before the shared question exists. Controlled elapsed and K independent; no claim of spontaneous activity from static identity baseline.

For each begin/think/readout, actual explicit dict/dataclass numeric leaves cross-checked against adapter export; fail if hidden tensor, missing p_ persistent fields, nonnumeric data, mismatched state, nonfinite values, or wrong bounded step control. The protected persistent state remains unchanged (check hash after each tick/readout). Query-state numeric bytes, embedded persistent and query scratch separately reported. `active_conservative_upper_bytes` is upper bound on retained declared model state (retained original persistent + exported query-state tensors including embedded persistent even if aliased + standalone current q + bounded steps integer) and output logits. The actual peak process RSS includes transient internal math allocations, model slow weights, NumPy/Torch libraries, validator copies, and OS overhead: it is **not** a per-op activation allocator trace; the retained-state cap is not a hard cap on all process heap allocation. Scratch inside readout may allocate additional transient temporaries (simple matrix read uses actual learned key/read operations). No hidden per-episode dictionary, token store, truth, index or solver in audited adapters; cannot claim arbitrary malicious native models cannot hide data in globals or unobserved bootstrap code.

Preserve P0 preseal limitation: host denied ptrace and Landlock unavailable in P0. P0.1 actual file/network Python audit read/attempt logs, native postseal tests, startup allowlist. Still no complete kernel syscall audit for native model bootstrap. Trusted reviewed fixed model-loader assumption; actual evaluated worlds are created **after** OS sealing, and model bootstrap never receives their history or future question. No native code execution from arbitrary user-provided checkpoints/pickle. Scoped G8 PASS does not imply adversarial native bootstrap isolation (PARTIAL), G1/G2 or strict PS08 natural speech/programming abilities.

## Current evidence

- P0 unchanged, 5/5 infrastructure tests replayed.
- P0.1 9/9 isolated tests (unit-paired.log); P0.1 diagnostic learned B5 native batch vs incremental adapter parity 12/12 exact state+logits (diagnostic/learned-matrix-parity.json). Root-trained NumPy weights are loaded frozen, no optimizer moments in worker. Adapter observe calls actual Matrix.encode(initial=...), readout calls actual Matrix.read. The adapter's think and idle are explicit shallow identity controls, not deliberation.
- B5 frozen 3 seeds x 3 advanced diagnostic families, 9/9 boundary checks and matching logits; 3/9 correct. Not evidence of composition or true transfer ability. Results beside main experiment: sealed-B5-advanced-diagnostic-s11/23/47.
- Untrained new Torch GRU 7/7 boundary diagnostic, correct1/7 (early implementation). Untrained new Torch DeliberationModel advanced smoke (three worlds) K4 + fixed query clock4 + sealed idle K2 elapsed4: 3/3 boundary and parent equivalence; 1/3 correct. Tests actual sequence and interface, not learned capability. CPU-only. See diagnostic/ for raw records. These diagnostic results preserve the source-hash versions they ran (earlier development variants not represented as final model).
- Independent reviewer G12 sealed representative outputs in results/sealed-g12-s*/ and paired outputs results/sealed-pair-s*/ when completed. Absence of output is not a pass.

Nothing here launches real agent, calls APIs, opens GPU, touches production H02/H03, or grants alpha readiness.

## Final independent G12 scoped evidence

Independent reviewer completed all three committed frozen B5 candidates. The confirmation commitment matches original prereg; all model hashes match the candidate freeze list; raw stage protocols, plan/rows hashes, source hashes and state byte cap independently reverified in aggregate.py.

| scope | actual boundary | actual correctness |
|---|---:|---:|
| F01/F02/F03/F04, one fixed fresh world/family/seed, independent G12 seed | 12/12 | 12/12 |
| F02 pairs, one per training seed, both states staged before shared question | 3/3 pairs (6 workers) | 3/3 pairs both answers correct, all 3 class predictions changed |
| Advanced diagnostic, separate public seed (not G35) | 9/9 | 3/9 |

Persistent model state exactly 1,024 bytes. Checkpoint numeric-state-v2 complete wire representation 1,804–1,805 bytes. Declared retained-state conservative peak including q and output = 2,436 bytes. G12 12-worker process peak RSS 29,020 KiB (~28.3 MiB), median model begin/think/readout 0.05094 ms, median full process time 0.1271 s. Query K=0 for this shallow B5. Counts and exact source/weight/plan/row verification recorded in AGGREGATE.json and aggregate-final.log. Reviewer produced all strict records, no training agent accessed private seed. Main G1/G2 independent larger-sample gate results are in reviewer evidence, not inferred from 12 boundary examples.

This final evidence validates fixed 1 KiB learned numerical state and causal recall for sampled structured tasks under the actual closed-worker boundary. It does not validate natural-language histories, real Pisces living behavior, learned idle improvement, useful extra query ticks, complex unseen task transfer, G3–G7, or arbitrary-code bootstrap isolation. Do not use random-model diagnostic tests to claim substantive learned capability.
