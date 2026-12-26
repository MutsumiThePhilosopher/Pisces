#!/usr/bin/env bash
# Local Linux Broker and fabricated evidence only.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH=.:tests SHELLM_ENV=local PYTHONHASHSEED=0

python3 -B -m pisces_h01.continuity.personal_migration \
    experiments/personal_state/migration/FIXTURE.json
python3 -B tests/reap.py python3 -B -m unittest -v \
    experiments.personal_state.migration.test_migration.PacketTests \
    experiments.personal_state.migration.test_migration.NativeTests \
    experiments.personal_state.migration.test_migration.PrivateShape.test_local_archive_never_joins_private_provider_frame \
    experiments.personal_state.migration.test_migration.PrivateShape.test_scoped_live_paired_self_report_withdraws_without_archive_fallback \
    experiments.personal_state.migration.test_migration.PrivateShape.test_private_refusal_and_reopening_require_fresh_independent_need \
    experiments.personal_state.migration.test_migration.PrivateShape.test_private_h03_only_uses_separately_approved_alias \
    experiments.care_loop.test_personal_bootstrap \
    experiments.personal_state.impression_care.test_restore \
    experiments.personal_state.paired_history.test_review
