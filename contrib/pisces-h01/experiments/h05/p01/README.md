# Pisces H05-P0.1 — Learning Foundation

Isolated CPU research workspace, derived from frozen public P0 commit
`3757b43f4dc3c4eea0002fd7405b8069b7d7f1e4`. Original P0 source and raw immutable
archives (386 manifest entries verified) are external `inputs/`; no production code,
identity, GWT, journal, gateway, ledger or model API is modified. Research was kept isolated during the original budget window; this is the subsequently authorized public research release.

## Evidence and execution
- `prereg/` frozen protocol, independent confirmation commitments, source/dependency
  hashes, initial traceability matrix. Actual stage status is added separately.
- `p01_schema.py`, `p01_data.py`: shared visible numeric codec, evaluator-only truth
  and symbolic upper bound. Model imports only the codec, never truth.
- `models/core.py`, `train/foundation.py`: PyTorch CPU GRU/LSTM, static, no-state,
  learned-associative matrix, real history-first multi-query BPTT and ablations.
- `numpy_backup/`: independent dense delta-rule matrix with analytic BPTT;
  finite-difference gradient check and matched-world single/multi-query control.
- `models/deliberation.py`, `deliberation/`: separate question-conditioned ticks
  and no-question idle dynamics; G3–G5 only after foundation gate.
- `closed/`: versioned numerical state, process isolation, post-seal native syscall
  restriction, readout and recovery controls.
- `p01/`: CMM and Plastic CTM causal intervention engineering and support tasks.
  Official upstream source availability is explicitly recorded; fixtures are not
  upstream mechanism/ability evidence.
- `review/`: independent datasets and scoring, old checkpoint regression, raw
  candidate confirmation outputs under results/ once independently evaluated.
- `ops/budget.py`: cooperative, append-only resource ledger and per-run limits.

See prereg and the final report for exact stages and failures. The data are
structured synthetic environments, not real Pisces experience or general semantic
understanding. No authorization to enter H05-alpha/beta is implied.

## Final findings (2026-12-21)
G1/G2 PASS in controlled data; composite D01/mixed four gates PASS. Original
G3/G4/G5 FAIL; final single-seed 600-update feasibility does not reverse those
results. Official CTM/CMM/Plastic CTM additional empirical reproduction
NOT_RUN. Scoped custom context-fast G7 d8 PASS, longer interference and
new affine combinations FAIL; no automatic alpha. Public traceability, completed seed reveals, code and selected independently
verified summaries accompany this release. Bulk per-world outputs, frozen
weights and original full archive are retained separately; see PUBLIC_RELEASE.md.
Keep the original P0 baseline separately.

The resource ledger is historical. To reproduce, set a new operator-approved
local CPU budget/deadline and use the frozen training/evaluator commands from
prereg and the relevant stage directories. Do not change original gates.

For publication scope, reproduction workflow and original file hashes, see [PUBLIC_RELEASE.md](PUBLIC_RELEASE.md).
