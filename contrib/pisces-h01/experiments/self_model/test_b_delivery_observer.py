"""Read the signed paired delivery outcomes of existing local exchange fixtures."""
from collections import Counter
import argparse
import json
from pathlib import Path
import unittest

from continuity_fixture import AsyncCase
from experiments.self_model.observe_autonomy import ObservationStream
from pisces_h01.continuity.journal import uuid4
import test_managed_direct as direct
import test_managed_messages as messages
import test_receipt_deadline as receipts


class DeliveryEvidence(AsyncCase):
    output_dir = None
    setUp = direct.Direct.setUp
    post = direct.Direct.post
    count = direct.Direct.count
    clean = messages.Correspondence.clean

    def drive(self, scenario, **kwargs):
        incremental = []
        observer = None

        async def observed(journal, thread, gate, provider):
            nonlocal observer
            observer = ObservationStream(self.control, gate.grant.id)
            incremental.extend(observer.poll())
            await scenario(journal, thread, gate, provider)
            incremental.extend(observer.poll())

        super().drive(observed, **kwargs)
        before = self.control.view.read_bytes()
        incremental.extend(observer.poll())
        self.assertTrue(observer.stopped)
        self.assertEqual(ObservationStream(self.control, observer.grant).poll(), incremental)
        self.assertEqual(ObservationStream(self.control, uuid4()).poll(), [])
        self.assertEqual(self.control.view.read_bytes(), before)

        records = [(row, item) for row in incremental
                   for item in row["details"].get("correspondence", ())]
        self.assertTrue(records, "Observer omitted all paired correspondence")
        actual = {row["step_id"] for row in self.native.rows("delivery")}
        delivery_refs = []
        for signed, item in records:
            self.assertFalse(set(item) & {"body", "body_hash", "ticket", "digest", "text", "content"})
            if "delivery_ref" in item:
                self.assertIn(item["state"], ("simulated", "sent"))
                self.assertIn(item["delivery_ref"], signed["refs"])
                self.assertIn(item["delivery_ref"], actual)
                delivery_refs.append(item["delivery_ref"])
        self.assertEqual(len(set(delivery_refs)), len(delivery_refs))
        self.assertEqual(sum(item["state"] == "sent" for _, item in records), 0)
        self.assertFalse(any(op == "chat.postMessage" for op, _ in self.web.calls))
        self.records = [item for _, item in records]
        self.native_receipts = len(actual)
        self.trace_text = json.dumps(incremental)

    def require_summary(self, name, expected, native, private):
        states = Counter(f"{row.get('purpose', row['kind'])}.{row['state']}"
                         for row in self.records)
        for key, number in expected.items():
            self.assertEqual(states[key], number, states)
        matches = sum("delivery_ref" in row for row in self.records)
        self.assertEqual(matches, sum(row["state"] == "simulated" and row["kind"] != "followup"
                                      for row in self.records))
        self.assertEqual(self.native_receipts, native)
        for value in private:
            self.assertNotIn(value, self.trace_text)
        if self.output_dir:
            report = dict(states=dict(sorted(states.items())), bound_simulated_delivery_refs=matches,
                          native_synthetic_delivery_rows=native, observation_cold_replay=True,
                          view_unchanged=True, wrong_grant_rows=0, plaintext_checks=len(private),
                          external_model_requests=0, external_messages_sent=0, formal_B="NOT_RUN")
            (self.output_dir / f"{name}.json").write_text(json.dumps(report, sort_keys=True) + "\n")

    def test_multiple_replies_and_separate_initiative(self):
        messages.Correspondence.test_M05_C11_three_parts_plus_fresh_unprompted_initiative(self)
        self.require_summary("initiative", {"reply.simulated": 3, "share.simulated": 2}, 5,
                             ("What changed?", "A new chapter appeared.", "I found a different reading."))

    def test_independent_lookup_and_followup_answer(self):
        messages.Correspondence.test_M05_C11_initial_separate_lookup_then_detail(self)
        self.require_summary("followup", {"reply.simulated": 1, "answer.simulated": 1,
                                         "followup.simulated": 1}, 2,
                             ("Can you check the current edition?", "The inscription reads"))

    def test_intervening_correction_stops_prior_answer(self):
        messages.Correspondence.test_M05_C05_intervening_correction_supersedes_delayed_detail(self)
        self.require_summary("correction", {"reply.simulated": 2, "followup.superseded": 1,
                                           "answer.simulated": 0, "answer.reserved": 0}, 2,
                             ("Correction. Lyon. Which country?", "Rome is in Italy."))

    def test_uncertain_attempt_has_no_confirmed_delivery(self):
        receipts.ReceiptDeadline.exercise(self, lost=True)
        self.require_summary("uncertain", {"reply.no_reply": 1, "share.reserved": 1, "share.unknown": 1,
                                          "share.simulated": 0}, 1,
                             ("Let me know about the map.", "I found the map."))
        self.assertFalse(any(row.get("delivery_ref") for row in self.records))

    def test_expired_before_dispatch_stays_silent(self):
        receipts.ReceiptDeadline.abort(self, "tool_expired")
        self.require_summary("expired", {"reply.no_reply": 1, "share.reserved": 1, "share.skipped": 1,
                                        "share.simulated": 0}, 0,
                             ("Is the bridge open?", "The bridge is open."))
        self.assertFalse(any(row.get("delivery_ref") for row in self.records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--out", type=Path)
    args, remaining = parser.parse_known_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        DeliveryEvidence.output_dir = args.out
    unittest.main(argv=[__file__, *remaining])
