# D01 context-conditioned write strong-boundary adapter lane

This is the exact trained candidate source with its actual write mode and learned slow weights. Main loader models/deliberation_context.py staged flat with context_write_matrix.py, role_matrix.py, core.py, deliberation.py and public p01_schema.py (all hashed). No trainer/evaluator modules in child. Root authorized local CPU evaluation only.

**Version note.** The original G35 v1 sealed-worker warmup called think(1) even for a valid model constrained to K0. Initial actual D01 run failed before history generation: "shallow control has exactly zero extra ticks." Preserved unchanged at diagnostic-s11-pre-v2. The independently derived ../g35_v2/ fixes only bootstrap warmup: query K0 warmup uses think(0), no idle requested means no warmup advance. For actual K0, current q arrives after restore, then begin_query performs legitimate memory read and readout, with zero think(1) calls. Original G35 files and all reviewer raw results preserved.

## Reproduce public diagnostic

From this directory:
```sh
OPENBLAS_NUM_THREADS=1 python -B run_d01.py \
 --state-model ../../results/context-d01-original-state-2k-s11/weights.npz \
 --control-model ../../results/context-d01-original-x_control-2k-s11/weights.npz \
 --state-sha256 750cbc7a2f6beaa657df8b7b958d733f768a20c2fe0c1265c6ee4f9aeea7f852 \
 --control-sha256 56bc053196d13d2ceb23eb86810953271ff5df490bd054e6c899662d2f0035f9 \
 --namespace diagnostic --seed 981557 --runtime-path /tmp/p01-deps --results diagnostic-replay
```

Actual diagnostic, not blind confirmation: four independent sealed workers (state / x_control × changed acted / untouched), all sealed before one fresh D01 world, both exact direct core history state and incremental adapter bitwise equal, all numeric restore acknowledgements before both q's generated. 4/4 boundary and direct-logit match pass, 4/4 answers correct. This one random conditional world happened to give both modes correct on both strata and cannot distinguish the two write mechanisms. 1KiB persistent state, retained state+q+workspace/logits conservative cap reported 2708B, max child RSS223712KiB, sum CPU8.38s. All exact source/model hashes and raw events/worker reads preserved in diagnostic-s11-v2.

## Independent confirmation

Reviewer supplies frozen candidate weights and dedicated blind seed privately, e.g. same command with --namespace confirm --seed-stdin --confirm-commitment COMMIT --commit-file ../../prereg/blind_seed_d01_repair.sha256 and actual frozen per-seed matched model SHA. Select one fixed first eligible world under cap8 before q, then identical question for each stratum across both modes; record no rejected sample as success. Confirm outputs secret/derived world/target identity commitments, never actual seed. Source/profile/caps and every raw readout retained; see PREREG_D01.md. Full matched D01 independent gate plus direct history ablations handled by reviewer; one representative case per pair covers strict boundary only.

Native preseal full syscall audit PARTIAL remains. Numeric caps concern declared retained state; peak RSS includes transient math, slow weights and runtime. No deployment or real Pisces interactions.
