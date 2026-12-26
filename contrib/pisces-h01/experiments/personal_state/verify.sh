#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 1 ]; then
    printf '%s\n' 'usage: bash verify.sh /absolute/new-output-directory' >&2
    exit 2
fi
case "$1" in
    /*) out=$1 ;;
    *) printf '%s\n' 'output directory must be absolute' >&2; exit 2 ;;
esac
cd "$(dirname "$0")"
sha256sum -c INPUTS.sha256
mkdir "$out"
cd ../..
export SHELLM_ENV=local
export PYTHONPATH=.:tests:experiments/cd:experiments/h03_attention
export PISCES_AE_B_INQUIRY_EVIDENCE="$out/inquiry.jsonl"
export PISCES_AE_B_REFUSAL_HELP="$out/refusal-help.jsonl"
export PISCES_AE_B_LATE_PROOF="$out/late-proof.jsonl"
export PISCES_AE_CHAIN_EVIDENCE="$out/h02-feedback.jsonl"
export PISCES_AE_D_TWOHOP_EVIDENCE="$out/recall.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v \
    experiments.personal_state.replay.NativeCareAndThought \
    experiments.personal_state.test_cwm_projection.CurrentCwm \
    experiments.cd.native_ae_b_inquiry \
    experiments.cd.native_ae_b_refusal_and_help.RefusalAndHelp.test_declined_stays_quiet_and_unrelated_help_continues \
    experiments.cd.native_ae_b_refusal_and_help.RefusalAndHelp.test_answered_target_is_not_asked_again \
    experiments.cd.native_ae_b_late_proof_authority.LateProofAuthority.test_current_status_withdrawal \
    experiments.cd.native_ae_b_late_proof_authority.LateProofAuthority.test_operation_permission_withdrawal \
    experiments.cd.native_ae_b_late_proof_authority.LateProofAuthority.test_unrelated_source_withdrawal \
    experiments.cd.native_ae_source_feedback_reuse.SourceFeedbackReuse.test_related_replacement_changes_later_effect \
    experiments.cd.native_ae_d_twohop.TwoHopDispatch \
    experiments.h03_attention.test_background_interrupt 2>&1 | tee "$out/native-tests.txt"
python3 -B tests/reap.py python3 -B -m experiments.personal_state.replay "$out/confirmation" \
    | tee "$out/confirmation.log"
python3 -B -m experiments.personal_state.score "$out/confirmation/traces.jsonl" "$out/results.json"
python3 -B -m experiments.personal_state.score_effects "$out" "$out/effects.json"
