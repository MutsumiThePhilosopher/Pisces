"""Scope and opportunity checks for one-slot arbitration."""

from contextlib import closing, contextmanager
import unittest
from unittest.mock import patch

from independent import turn
from independent_replay import replay
from ledger import Ledger
from prediction_replay import NOW, event, seed


class IndependentTests(unittest.TestCase):
    def setUp(self):
        # Exercise the finite opportunity cost without requiring prior browser sessions.
        items = [(f"reading/{i}", [(i, True, False)]) for i in range(3)]
        source = patch("independent.document_observations", return_value=items)
        source.start()
        self.addCleanup(source.stop)

    def test_opportunity_cost(self):
        base = replay("idle-only")
        shared = replay("shared")
        self.assertEqual(base["effects"], [6, 6])
        self.assertEqual(base["findings"], [])
        self.assertEqual(shared["effects"], [5, 4])
        self.assertEqual(base["arrivals"], shared["arrivals"])
        self.assertEqual(base["outstanding"], [1, 0])
        self.assertEqual(shared["outstanding"], [2, 2])
        self.assertEqual(shared["max_wait_completed"], 3)
        for arm in (base, shared):
            # Reconstruct FIFO waits independently from the actual action sequence.
            arrivals = [[0, *range(1, 12, 2)], [0, *range(2, 12, 2)]]
            waits = [t - arrivals[r["slot"]].pop(0) for t, r in enumerate(arm["turns"])
                     if r["action"] == "check" and r["applied"]]
            self.assertEqual(max(waits), arm["max_wait_completed"])
            self.assertEqual(list(map(len, arrivals)), arm["outstanding"])
        self.assertEqual(len({f["digest"] for f in shared["findings"]}), 3)
        for arm in (base, shared):
            self.assertTrue(all(r["offers"] == 2 and r["applied"] for r in arm["turns"]))
            self.assertEqual(sum(arm["effects"]) + len(arm["findings"]), 12)

    def test_private_labels_and_restart(self):
        reference = replay("shared")
        self.assertEqual(reference, replay("shared", labels=("other-b", "other-a")))
        self.assertEqual(reference, replay("shared", restart=False))
        self.assertEqual(replay("shared", overdue=61)["effects"], [6, 6])

    def test_separate_grants_and_revocation(self):
        with closing_db() as a, closing_db() as b, closing_db() as own:
            for db in (a, b):
                seed(db, (), label="same")
            def revoke(db):
                db.ingest(event("grant", "cancel", {"action": "check", "allowed": False}, version=2))
            revoke(a)
            chosen = turn([a, b], own, NOW, before_settle=revoke)
            self.assertEqual(chosen["slot"], 1)
            self.assertEqual(chosen["offers"], 1)
            self.assertFalse(chosen["applied"])
            for db in (a, b):
                self.assertFalse(db.status()["effects"])
            self.assertEqual(b.status()["receipts"][0]["reason"], "revoked_or_ungranted")
            self.assertEqual(turn([a, b], own, NOW+1)["action"], "study")
            with self.assertRaises(ValueError):
                turn([a, a], own, NOW)

    def test_no_people_needed_and_saturation(self):
        with closing_db() as own:
            actions = [turn([], own, NOW+i)["action"] for i in range(4)]
            self.assertEqual(actions, ["study"] * 3 + ["rest"])
        with closing_db() as own:
            self.assertEqual(turn([], own, NOW, "user-only")["action"], "rest")




@contextmanager
def closing_db():
    db = Ledger(":memory:")
    with closing(db.db):
        yield db


if __name__ == "__main__":
    unittest.main()
