"""A disputed calendar outcome must not drive the next offer."""

from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import tempfile
import unittest

from support import prepare
from support_feedback import Feedback
from support_replay import SEEDS, sample
from support_series import visit


def record(path, packet, delta):
    store = Feedback(path)
    proposal = prepare(packet)
    with closing(store.db):
        return store.observe(proposal, dict(proposal=proposal, status="observed",
                                            revision=proposal["base_revision"]+1,
                                            slot=proposal["to_slot"], goal_delta=delta))


def replay():
    report = {}
    for label, values in (("positive_first", [12, -8, 12]), ("negative_first", [-8, 12, -8]),
                          ("duplicate", [12, 12]), ("negative", [-8, -8])):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"feedback.db"
            packet, truth = sample(SEEDS[0], 1, "weak_evidence")
            for delta in values:
                record(path, packet, delta)
            packet["item"]["id"] = "next"
            row = visit(path, packet, truth, "recent")
            result = row["result"]
            report[label] = dict(values=values, eligible=row["observations_before"],
                                 prepared=result["prepared"] is not None, offered=row["offered"],
                                 verified=result["confirmed_move"], gain=result["observed_goal_delta"],
                                 actual=row["actual_goal_delta"])
    return report


class ConflictTests(unittest.TestCase):
    @needs_fixture("support-conflict.json")
    def test_orders(self):
        rows = replay()
        for key in ("positive_first", "negative_first"):
            self.assertEqual(rows[key]["eligible"], 0)
            self.assertFalse(rows[key]["offered"])
            self.assertTrue(rows[key]["prepared"])
            self.assertEqual(rows[key]["actual"], 0)
        self.assertTrue(rows["duplicate"]["verified"])
        self.assertGreater(rows["duplicate"]["gain"], 0)
        self.assertEqual(rows["negative"]["eligible"], 1)
        self.assertFalse(rows["negative"]["offered"])
        self.assertEqual(rows, json.loads(Path(__file__).with_name("evidence").joinpath("support-conflict.json").read_text()))

    def test_only_disputed_revision_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"feedback.db"
            packet, _ = sample(SEEDS[0], 1, "helpful")
            newer = dict(packet, item=dict(packet["item"], revision=packet["item"]["revision"]+1))
            peer = dict(packet, subject="other")
            for case, delta in ((newer, 5), (peer, 7), (packet, 12)):
                self.assertTrue(record(path, case, delta))
            for case in (dict(packet, target_slot="third"), packet, dict(packet, target_slot="third")):
                self.assertFalse(record(path, case, 12))
            store = Feedback(path)
            with closing(store.db):
                self.assertEqual(store.db.execute("SELECT destination,delta FROM disputed_moves").fetchall(),
                                 [("third", 12)])
                self.assertEqual([r["goal_delta"] for r in store.history(packet, 1)], [5])
                self.assertEqual([r["goal_delta"] for r in store.history(peer)], [7])


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
