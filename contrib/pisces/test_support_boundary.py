"""Check agreement between the isolated schedule worker and persisted evidence."""
from contextlib import closing
import unittest

from initiative_replay import sandbox_worker
from support_feedback import Feedback
from support_replay import Desk, SEEDS, WORKER, sample


def run_case(step=None, change=None, **inputs):
    packet, truth = sample(SEEDS[0], 1, "helpful")
    packet.update(strategy="selective")
    packet.update(inputs)
    desk = Desk(packet, truth)
    store = Feedback(":memory:")

    def receive(request):
        reply = desk.receive(request)
        if step == request["step"]:
            reply = change(reply)
        if request["step"] == "verify":
            store.observe(request["proposal"], reply)
        return reply

    with closing(store.db):
        result = sandbox_worker(packet, WORKER, receive)
        return result, desk.requests, store.history(packet)


class Boundary(unittest.TestCase):
    def test_goal(self):
        for delta in (True, 0.0, "10", -1441, 1441, None, -1440, 0, 1440):
            with self.subTest(delta=delta):
                result, _, rows = run_case("verify", lambda reply: dict(reply, goal_delta=delta))
                self.assertTrue(result["confirmed_move"])
                if type(delta) is int and abs(delta) <= 1440:
                    self.assertEqual(result["observed_goal_delta"], delta)
                    self.assertEqual(rows[0]["goal_delta"], delta)
                else:
                    self.assertEqual(result["status"], "unknown_goal_outcome")
                    self.assertIsNone(result["observed_goal_delta"])
                    self.assertFalse(rows)

    def test_scope(self):
        def substitute(reply):
            proposal = reply["proposal"]
            return dict(reply, proposal=dict(proposal, base_revision=float(proposal["base_revision"])))

        result, requests, _ = run_case("offer", substitute)
        self.assertEqual(requests, ["offer"])
        self.assertEqual(result["status"], "unverified_consent")
        for change in (substitute, lambda r: dict(r, revision=float(r["revision"]))):
            result, _, rows = run_case("verify", change)
            self.assertFalse(result["confirmed_move"])
            self.assertFalse(rows)

    def test_no_implied_offer(self):
        packet, _ = sample(SEEDS[0], 1, "helpful")
        row = packet["history"][0]
        for inputs in (dict(strategy="selectiv"), dict(strategy="reactive", requested="false"),
                       dict(history=[dict(row, verified="false")]), dict(history=[dict(row, goal_delta=1441)]),
                       dict(target_open="false"), dict(item=dict(packet["item"], optional="false"))):
            with self.subTest(inputs=inputs):
                _, requests, rows = run_case(**inputs)
                self.assertFalse(requests)
                self.assertFalse(rows)
