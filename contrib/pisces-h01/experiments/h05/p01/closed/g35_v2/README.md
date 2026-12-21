# G35 representative sealed pairing lane

Independent derivation of P0.1 closed harness. G12 source/profile and reviewer artifacts remain untouched. Core checkpoint envelope includes G35 contract profile; do not compare it to G12 profile by equality. Native seccomp/codec files are exact original-copy implementations. Additional frozen idle control is explicitly requested from candidate (requires advance signature supporting freeze). No production Pisces or resource changes.

## Run independent reviewer-confirmed plan

After candidate/configuration/weight SHA lock, from this directory:
```sh
printf '%s\n' "$G35_SEED" | OPENBLAS_NUM_THREADS=1 python -B run_g35.py \
 --mode query --core ../../models/deliberation.py \
 --model "$LOCKED_CANDIDATE" --model-sha256 "$LOCKED_SHA" \
 --dependency ../../models/core.py --dependency ../../p01_schema.py \
 --runtime-path /tmp/p01-deps --results "$RESULTS_DIR" \
 --namespace confirm --seed-stdin --confirm-commitment "$G35_COMMITMENT" \
 --max-state-bytes 1024 --max-active-bytes 8192
```

Use query both recurrence and FF candidates, shallow dedicated K0 candidate, idle learned idle. Plans fixed in PREREG_G35.md; no result-based case selection. Seed commitment must be dedicated blind_seed_g35.sha256, never G12. The independent evaluator supplies seed privately via stdin. PLAN and ROWS redact seed/derived seed/world identifiers to commitments. Raw worker logs contain no history/labels/future question.

Each world has separate fresh OS-sealed workers for all arms; a single history encoded by the parent only once and exact numeric snapshot independently restored by each worker. Every worker is sealed **before world creation** and confirms restored state and any on-worker idle computation **before the one shared q is generated**. Baseline K0 still reads current q and memory via begin_query + readout. K8 executes exactly eight think(1) calls; paired trusted reference also evaluates think(K8) bulk form. Compare fixed one-step aggregate and sequential outputs to worker. Repeat arm independently restores and computes the same q; logits must be bitwise repeat-equal. Query work never feeds persistent state. Idle elapsed16/K4 vs elapsed16/K0 clock-only and explicit frozen-K4 executes model's freeze=True; all three use identical q public clock16, query K0. Frozen/clock state hashes required unchanged. Capability metrics reported separately from boundary and repeat verification.

Retained persistent/query tensor/counter cap, actual live fields accounting, model weight/profile/hash checks, seccomp deny-default native probes, and startup read audit inherited. Native preseal audit remains PARTIAL (no full kernel tracing); model loader trusted. Declared active upper bytes account persistent copy/scratch/output representation, not transient math allocator internals. Peak RSS includes full process. CPU and wall seconds measured; multiple workers can coexist while blocked awaiting q, per-worker peak RSS is not simultaneous aggregate memory.

## Actual diagnostic smoke (random untrained Torch model)

Local numeric weights diagnostically created with seed440, matrix K16/V16, hidden16, max query ticks16. No optimizer training. Source hashes and complete logs under diagnostics.

- diagnostic/query-smoke: one F05_COMB world, separate K0/K8/K8-repeat workers, all boundary checks passed and K8 repeat equals bit-for-bit. Both parent reference variants match. Actual 0/3 correct for untrained model. CPU5.48 s; peak child RSS223992 KiB.
- diagnostic/idle-smoke: one F04+32 world, separate clock-only, actual elapsed16/K4, frozen4, actual-repeat workers, all boundary checks passed and repeat bitwise. Clock-only and frozen state unchanged. Actual 0/4 correct for untrained model. CPU7.50 s; peak child RSS224068 KiB.

These prove actual implementation of independent query and idle pathways under sealed boundary only. Do not infer G3–G5 capability from an untrained fixture. Independent main 512-world per-condition, 3-seed gate scoring remains evaluator responsibility. If no approved frozen trained candidate is available, learned G35 strong-boundary evaluation remains NOT_RUN; otherwise evaluate exactly locked candidates.

## v2 warmup-only compatibility correction

An actual true-shallow model legitimately accepts only K0. Original v1 worker.py warmup always invoked think(1), triggering load_core rejection **before a historical world or current q existed** for the shallow sealed cases. This is harness mismatch, not failure of the actual shallow model's memory/readout performance. v2 changes profile identifier to g35.v2 and warmup only: invoke dummy think(0) when formal q budget K0; only K>0 invokes think(1). When idle budget is zero do not perform dummy advance tick. Formal query/readout remains untouched, K0 performs same legal memory read in begin_query and direct output. Original g35 v1 code/plans/raw failures stay unchanged. Rerun locked shallow candidate weights with same independent seed and configuration, using new output directories from this v2 path; do not retune or combine old failures as learned metrics. Report actual v2 success/failure separately. D01 actual seed11 shallow paired diagnostic independently verified v2 boundary on four readouts, no provider calls and no fake K>0.
