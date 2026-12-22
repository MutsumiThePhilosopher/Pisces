# H03 unified native review candidate (2026-12-21)

Base: `59e782f5fc6759d1b3fd913a6de1b5e16cb93b75`. This is one cumulative review candidate, not a deployed runtime update. Apply all numbered parts together on a clean checkout at the pinned base; do not stack other independently published patches over it. For example, copy the parts to a temporary directory, concatenate in filename order, run `git apply --check combined.patch`, then `git apply combined.patch`. The independent unknown-process crash test may be applied separately.

Included: native multi-producer election/fences, exact shared-wire dedup, quiet listener and rest recovery, bounded archive with raw scan budget, idle inquiry, native resource compute. All flags default off; explicit synthetic fixture scope. No real models, external effects, or production deployments.

The targeted suite ran all modules in the same patched tree, 37 passed and 5 subtests passed in 69.13 seconds (one Python multiprocessing fork deprecation warning). This establishes coexistence of separately enabled features. Joint behavior still needs tests with all applicable flags enabled: common election currently bypasses the native scoped archive path when it presents a card, active inquiry still uses the legacy path, native world carrier lacks exact dedup metadata. These are tracked as integration work, not accepted functionality.

Reproduction from `contrib/pisces-h01`:
```sh
PYTHONPATH=.:tests:experiments/h03_attention python -m pytest -n 2 -q \\
  tests/test_synthetic_common_runtime.py \\
  experiments/h03_attention/test_formal_dedup_candidate.py \\
  experiments/h03_attention/test_quiet_listener.py \\
  experiments/h03_attention/test_process_rest_recovery.py \\
  experiments/h03_attention/test_beta_formal_archive.py \\
  experiments/h03_attention/test_beta_consolidation.py \\
  tests/test_signed_cue_recall.py \\
  experiments/h03_attention/test_idle_inquiry_candidate.py \\
  experiments/h03_attention/test_resource_compute_native.py
```

The additional process-crash test demonstrates an unknown presented synthetic provider call blocks gateway model re-entry after owner loss; unrelated inbox facts still project. It passed separately. No production changes are applied by this artifact commit.
