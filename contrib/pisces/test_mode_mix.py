"""Paired intervention on the controller's competition for one wake."""

from contextlib import closing
import json
import time
import unittest

from attention import decision_view
from attention_replay import seed
from cognition import decision_for
from forecast_inquiry import history
from ledger import Ledger
from prediction_replay import event
from test_forecast_inquiry import append_checks
from test_replay import instance


def prepare(db, load, weak):
    append_checks(db, 1, [0]*3+[1]*3 if weak else [1]*6)
    now = int(time.time())
    seed(db, load, now=now)
    return now


def sample(mode="competition", load=10, weak=False, enabled=True):
    db = Ledger(":memory:")
    with closing(db.db):
        now = prepare(db, load, weak)
        db.idle_choice = enabled
        db.attention = mode
        steps = []
        for tick in range(3):
            view = db.snapshot("timer", now+tick)
            message = decision_view(view)
            assert set(message) == {"workspace"} and "refs" not in json.dumps(message)
            candidate = db.propose(view, decision_for(message, "script"), now+tick)
            receipt = db.settle(candidate["id"], now+tick)
            assert receipt["status"] == "applied"
            steps.append(dict(action=receipt["action"], investigations=len(history(db)),
                              bids={b["source"]: b["priority"] for b in view["workspace"]["bids"]}))
        return steps


def experiment():
    return dict(strong=sample(), weak=sample(weak=True), no_journal=sample("no-journal", weak=True),
                no_inquiry=sample(enabled=False), loaded=sample(load=60), masked=sample("no-load", 60),
                hard_limit=sample("no-load", 90))


class Competition(unittest.TestCase):
    def test_interventions(self):
        result = experiment()
        actions = {key: [s["action"] for s in steps] for key, steps in result.items()}
        self.assertEqual(actions["strong"], ["explore", "associate", "rest"])
        self.assertEqual(actions["weak"], ["associate", "explore", "rest"])
        self.assertEqual(actions["no_journal"][0], "explore")
        self.assertEqual(actions["no_inquiry"][0], "associate")
        self.assertEqual(actions["loaded"], ["rest"]*3)
        self.assertEqual(actions["masked"][0], "explore")
        self.assertNotIn("explore", actions["hard_limit"])
        self.assertEqual([s["investigations"] for s in result["weak"]], [0, 1, 1])

    def test_preemption(self):
        db = Ledger(":memory:")
        with closing(db.db):
            now = prepare(db, 10, False)
            db.attention, db.idle_choice = "competition", True
            self.assertNotIn("explore", db.snapshot("inbox", now)["options"])
            view = db.snapshot("timer", now)
            pending = db.propose(view, decision_for(decision_view(view), "script"), now)
            self.assertEqual(pending["action"], "explore")
            db.ingest(event("expectation", "urgent", dict(label="urgent", due=now),
                            subject="source", version=7, at=now))
            self.assertEqual(db.settle(pending["id"], now)["reason"], "superseded_broadcast")
            self.assertFalse(history(db))
            current = db.snapshot("timer", now)
            self.assertNotIn("explore", current["options"])
            self.assertEqual(decision_for(decision_view(current), "script")["action"], "check")

    def test_native(self):
        for weak, expected in ((False, "explore"), (True, "associate")):
            with instance(f"mixed-{int(weak)}") as run:
                db = Ledger(run.state / "control.sqlite3")
                with closing(db.db):
                    prepare(db, 10, weak)
                run.start(attention="competition", idle_choice=True)
                candidate = run.candidate(trigger="startup", epoch=2)
                self.assertEqual(candidate["action"], expected)
                self.assertEqual(run.receipt(candidate)["status"], "applied")
                self.assertEqual(len(run.ask("status")["forecast_inquiries"]), int(not weak))


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
