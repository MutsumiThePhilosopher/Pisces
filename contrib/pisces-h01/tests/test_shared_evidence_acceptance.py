"""Offline acceptance for receipt-backed shared evidence (synthetic transport)."""
from dataclasses import replace
import unittest

from continuity_fixture import AsyncCase, invoke
from pisces_h01.codec import Rejected, hashed
from pisces_h01.continuity import activity, feedback
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.native import Host
from pisces_h01.runtime import session
import test_managed_direct as base


class ActivityFinality(unittest.TestCase):
    def test_a_command_or_an_unsettled_effect_is_not_completed_work(self):
        settled = dict(state="finished", rc=0, result="receipt", capability="staged_local",
                       activity={"kind": "work_read"})
        self.assertEqual(activity.classify(settled)["kind"], "work_read")
        for update in ({"state": "running"}, {"result": None}, {"pending": True},
                       {"rc": 1}, {"partial": True}, {"refusals": ["not complete"]},
                       {"effects": [{"operation": "slack"}]}):
            with self.subTest(update=update):
                self.assertIsNone(activity.classify(dict(settled, **update)))


class SharedReceipt(AsyncCase):
    setUp = base.Direct.setUp
    post = base.Direct.post
    count = base.Direct.count

    def test_same_owner_two_targets_keep_distinct_sent_evidence(self):
        answers = {"ridges": "The ridges meet beside the north gate.",
                   "inlet": "The inlet opens beside the west gate."}

        async def scenario(j, t, g, provider):
            async def model(packet, _a, _q):
                if packet.envelope["role"] != "responder":
                    return "No change."
                text = packet.raw.decode()
                # Exact incoming phrases avoid matching the other target in history.
                key = "inlet" if "Where does the inlet open?" in text else "ridges"
                return answers[key]

            provider.respond = model
            async with Host(g, self.native) as host:
                direct = Paired(host, self.store, self.start)
                records = {}
                for target, question in (("ridges", "Where do the ridges meet?"),
                                         ("inlet", "Where does the inlet open?")):
                    self.post(question)
                    reply_id = await direct.poll()
                    self.assertTrue(reply_id)
                    waiting = feedback.read(j, g.grant, invoke(t))
                    pending = next((row for row, _, _ in waiting if row["id"] == reply_id), None)
                    self.assertIsNotNone(pending)
                    self.assertTrue(all("text" not in part and "receipt" not in part
                                        for part in pending["parts"]))
                    await direct.respond()
                    records[target] = j.get("reply", reply_id).data
                observed = {
                    row["received"]: row["parts"][0]
                    for row, _, _ in feedback.read(j, g.grant, invoke(t))
                }
                self.assertEqual(len(observed), 2)
                for target, question in (("ridges", "Where do the ridges meet?"),
                                         ("inlet", "Where does the inlet open?")):
                    record = records[target]
                    evidence = observed[question]
                    self.assertEqual(evidence["text"], answers[target])
                    self.assertEqual((evidence["step"], evidence["receipt"]),
                                     (record["out"], record["notice"]))
                    self.assertEqual(record["body_hash"], hashed(answers[target]))
                self.assertNotEqual(records["ridges"]["notice"], records["inlet"]["notice"])
                self.assertFalse(feedback.read(j, g.grant, replace(invoke(t), role="responder")))
                with session(self.control) as receipt_store:
                    receipt_store.drain()
                    crossed = dict(records["ridges"], notice=records["inlet"]["notice"])
                    with self.assertRaisesRegex(Rejected, "exchange_proof"):
                        feedback.product(receipt_store, crossed, False,
                                         reply_to=records["ridges"]["incoming"])
                self.assertEqual(self.count(), 2)

        self.drive(scenario, paired_dm=True, calls=8, options=dict(workspace=True))
