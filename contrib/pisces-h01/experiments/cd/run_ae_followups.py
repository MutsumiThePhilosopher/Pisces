"""Run the four matched groups added after the 85-test A–E integration batch."""

from . import run_ae_joint as joint


if __name__ == "__main__":
    care_case = "native_ae_b_late_proof_authority.LateProofAuthority"
    joint.GROUPS.update({
        "a-edit": joint.Group(("experiments.cd.native_ae_a_authoritative_edit.AuthoritativeEdit",),
                              {"PISCES_AE_A_EDIT_EVIDENCE": "a-edit"}),
        "b-late-proof": joint.Group((care_case + ".test_current_status_withdrawal",
                                     care_case + ".test_operation_permission_withdrawal",
                                     care_case + ".test_unrelated_source_withdrawal"),
                                   {"PISCES_AE_B_LATE_PROOF": "b-late-proof"}, care=True),
        "d-recertification": joint.Group(("experiments.cd.native_ae_d_same_text_recertification.SameTextRecertification",),
                                         {"PISCES_AE_D_RECERTIFICATION": "d-recertification"}),
        "source-feedback": joint.Group(("experiments.cd.native_ae_source_feedback_reuse.SourceFeedbackReuse",),
                                       {"PISCES_AE_CHAIN_EVIDENCE": "source-feedback"}),
    })
    joint.main()
