#!/usr/bin/env bash
# Local native Broker, reconstructed private shape, fabricated inputs only.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH=.:tests SHELLM_ENV=local PYTHONHASHSEED=0

bash experiments/personal_state/migration/verify.sh
python3 -B tests/reap.py python3 -B -m unittest -v \
    experiments.personal_state.private_cold.test_private_cold.Intake \
    experiments.personal_state.private_cold.test_private_cold.ColdHost.test_observe_only_current_gap_and_keep_recovery_receipt \
    experiments.personal_state.private_cold.test_private_cold.ColdHost.test_restart_needs_exact_carry_approval_and_preserves_valid_self_report
