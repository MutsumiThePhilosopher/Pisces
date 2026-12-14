"""Keep the missed recovery and verify the observation boundary."""

from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import tempfile
import unittest

from support import prepare
from support_feedback import Feedback
from support_replay import SEEDS, sample
from support_series import experiment, visit


class Consequences(unittest.TestCase):
    @needs_fixture("support-series.json")
    def test_replay(self):
        data = experiment()
        self.assertEqual(data, json.loads(Path(__file__).with_name("evidence").joinpath("support-series.json").read_text()))
        self.assertEqual([r["summary"]["actual_regressions"] for r in data["persistent"].values()], [15, 10, 3])
        self.assertEqual([r["summary"]["actual_improvements"] for r in data["transient"].values()], [15, 15, 3])
        for case in data["unverified"].values():
            self.assertEqual(case["summary"]["confirmed_goal_outcomes"], 3)
            self.assertEqual([row["history"] for row in case["first_seed"]], [0]*4)

    def test_verified_only_once(self):
        packet, _ = sample(SEEDS[0], 1, "helpful")
        move = prepare(packet)
        check = dict(proposal=move, status="observed", revision=move["base_revision"]+1,
                     slot=move["to_slot"], goal_delta=-9)
        store = Feedback(":memory:")
        with closing(store.db):
            for invalid in [dict(revision=move["base_revision"]), dict(slot=move["from_slot"]),
                            dict(proposal=move | dict(subject="unrelated")), dict(status="applied"),
                            dict(goal_delta=True), dict(goal_delta=1441), dict(goal_delta=None)]:
                self.assertFalse(store.observe(move, check | invalid))
            self.assertEqual(store.history(packet), [])
            self.assertTrue(store.observe(move, check))
            self.assertFalse(store.observe(move, check))
            self.assertEqual([r["goal_delta"] for r in store.history(packet)], [-9])
            self.assertFalse(store.history(packet | dict(subject="unrelated")))
            self.assertFalse(store.history(packet | dict(target_slot="elsewhere")))

    def test_no_authority_from_feedback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"memory.db"
            for case in ("lost_ack", "no_scope", "declined", "consent_revoked"):
                packet, truth = sample(SEEDS[0], 1, case)
                packet["item"]["id"] = case
                row = visit(path, packet, truth, "recent")
                self.assertEqual(row["observations_before"], int(case != "lost_ack"))
                self.assertEqual(row["agenda_changed"], case == "lost_ack")
                if case == "no_scope":
                    self.assertFalse(row["offered"])
