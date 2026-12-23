# H04/H06-CWM V4.6 offline review candidate

This directory documents OWL's original offline candidate. The service branch
connects its paired owner through [the managed inbox](../../docs/dual.md).
These fixtures stay in the development checkout and are excluded from releases.

Parent: 99b19e8dbdacf0d74b586c7df6b8ea98ec454344. The 20 source paths in this candidate were reconstructed from the archived V4.6 unified patch (SHA-256 cf130ed35c29717d7929cc22b3588efed02b5b7681cacdb4ad11f5a101f63290). All 116 pinned parent files and 127 resulting component files were independently compared byte for byte. Candidate integration remains disabled by default. This branch is a review candidate, not an installed runtime.

## Scope
- Source-bound observation and situation read paths, attributed knowledge, selected-stage forecasting, measurement progress recommendations.
- Explicit accepted prediction/measurement adoption, including deduplication, dated evidence, revocation and cold replay.
- Optional typed inquiry criteria attached to existing signed probe decks; old worksets and expired grants are rejected.

The archived full offline V4.6 review recorded 27/27 fixture cases in 11 lanes (one local fixture provider invocation, zero remote calls). The two new synthetic native fixtures are included here and can be run from the repository root:

```sh
PYTHONPATH=contrib/pisces-h01 python -B contrib/pisces-h01/experiments/cwm-v4.6/h04_prediction_adoption_fixture.py --archive .
PYTHONPATH=contrib/pisces-h01 python -B contrib/pisces-h01/experiments/cwm-v4.6/h02_native_probe_inquiries_fixture_v4.py --archive .
```

These exercise isolated temporary identities. Both preserve the original runtime authorization boundary; they do not establish deployed Worker outcome attribution, general goal verification or selection changes. R62, the separate prospective measurement lineage experiment, is outside this source candidate. Long-running operation, actual deployment compatibility, and behavioral improvements on new independently scored tasks remain to be tested. The complete earlier offline review archive and raw experimental evidence are retained separately for the project owner.
