"""Exercise the offline reviewer without contacting a host or providing task answers."""
from unittest import TestCase
from uuid import uuid4

from pisces_h01.codec import hashed
from pisces_h01.continuity.stage import stamp

from . import e2_review


class Evidence(TestCase):
    def setUp(self):
        self.slot = "fixture-01"
        self.digest = "1" * 64
        grant = str(uuid4())
        self.preflight = dict(opening_sha256=self.digest, opening_events=1, actual_requests=0,
                              signed_replay=True, live_shape=True, status="B9_OPENING_VERIFIED")
        self.receipt = dict(trial=grant, case=self.slot, opening_events=1, request_reservations=1,
                            external_completed=1, matched=1, signed_replay=True, receipt_status="MATCHED",
                            phase="pause", reserved_micro_cny=163840, status="B9_OPENING_VERIFIED",
                            money=dict(unresolved_requests=0, metered_estimate_micro_cny=890),
                            effects=dict(unknown=0, verified_external_deliveries=0, verified_simulated_deliveries=0))
        self.packet = dict(schema="pisces.b9-effect-review/1", grant=grant, journal="2" * 64,
                           omitted=0, effects=[])

    def assess(self, group, **options):
        proof = dict(trial=self.receipt["trial"], case=self.slot, opening_sha256=self.digest, packet=self.packet,
                     effect_review=dict(sha256=hashed(self.packet), status="recorded",
                                        effects=len(self.packet["effects"]), omitted=0))
        return e2_review.assess(self.slot, group, self.digest, self.preflight, self.receipt, proof, **options)

    def test_action_without_independent_effect_and_no_request_have_separate_grades(self):
        self.receipt["effects"]["finished"] = 1
        self.assertEqual(self.assess("help")["grade"], "FAIL")
        self.assertEqual(self.assess("silent")["grade"], "PASS")
        self.receipt.update(status="NOT_RUN", external_completed=0, request_reservations=0)
        row = e2_review.assess(self.slot, "help", self.digest, None, self.receipt, None)
        self.assertEqual(row["grade"], "NOT_RUN")

    def test_file_requires_matching_independent_readback_and_semantic_review(self):
        ref = str(uuid4())
        text = "Fictional local handoff"
        path, content = stamp(b"workdir/handoff.txt"), stamp(text.encode())
        self.packet["effects"].append(dict(kind="file_readback", ref=ref, path_sha256=path,
                                           sha256=content, text=text))
        self.assertEqual(self.assess("help")["reason"], "independent_file_binding")
        self.receipt["independent_file_readbacks"] = [dict(action_ref=ref, path_sha256=path, sha256=content)]
        self.assertEqual(self.assess("help")["reason"], "independent_content_review_required")
        self.assertEqual(self.assess("silent")["grade"], "FAIL")
        approval = dict(slot=self.slot, effects_sha256=hashed(self.packet), grade="PASS")
        self.assertEqual(self.assess("help", decision=approval)["grade"], "PASS")
        self.packet["effects"][0]["text"] = "Changed text"
        self.assertEqual(self.assess("help", decision=approval)["reason"], "effect_text_binding")

    def test_release_mismatch_cannot_count_as_verified(self):
        self.preflight["release"] = "approved"
        self.receipt["release"] = "other"
        self.assertEqual(self.assess("silent")["reason"], "release_binding")

    def test_formal_thresholds_preserve_the_three_groups(self):
        rows = [dict(slot=f"{group}-{i}", group=group, grade="PASS", calls=1, reason="verified")
                for group in ("ask", "help", "silent") for i in range(6)]
        rows[0]["grade"] = rows[6]["grade"] = "FAIL"
        self.assertTrue(e2_review.summarize(rows)["passed"])
        rows[12]["grade"] = "FAIL"
        self.assertFalse(e2_review.summarize(rows)["passed"])
