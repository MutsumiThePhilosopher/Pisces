"""Compare simulated effort, resource load and external forecasts independently."""
from contextlib import closing
import json
import unittest
from unittest.mock import patch

from attention import decision_view
from cognition import decision_for
from forecast_inquiry import history
from ledger import Ledger
from prediction_replay import NOW, event, seed
from test_forecast_inquiry import append_checks
from test_mode_mix import prepare
from test_replay import instance


def choose(db, now):
    view = db.snapshot("timer", now)
    message = decision_view(view)
    assert "projected_units" not in json.dumps(message)
    candidate = db.propose(view, decision_for(message, "script"), now)
    receipt = db.settle(candidate["id"], now)
    assert receipt["status"] == "applied"
    bids = view["workspace"]["bids"]
    return dict(action=receipt["action"], units=db.recent_units(now), inquiries=len(history(db)),
                projected={b["source"]: b["projected_units"] for b in bids if "projected_units" in b})


def trial(mode, load=10, weak=False):
    db = Ledger(":memory:")
    with closing(db.db), patch("time.time", return_value=NOW):
        prepare(db, load, weak)
        db.attention, db.idle_choice = mode, True
        return [choose(db, NOW+t) for t in (0, 59, 60, 61)]


def deadline(predictor):
    db = Ledger(":memory:", predictor=predictor, policy="value")
    with closing(db.db):
        seed(db, [False]*3, label="sample")
        db.attention = "paced"
        return choose(db, NOW)


def experiment():
    return dict(paced=trial("paced"), unpaced=trial("competition"), recall=trial("paced", weak=True),
                busy=trial("paced", 60), masked_load=trial("no-load", 60), unpaced_busy=trial("competition", 60),
                history=deadline("experience"), table=deadline("table"))


class PacingTests(unittest.TestCase):
    def test_allocation(self):
        r = experiment()
        actions = {k: [s["action"] for s in v] for k,v in r.items() if isinstance(v, list)}
        self.assertEqual(actions["paced"], ["rest", "rest", "explore", "associate"])
        self.assertEqual(actions["unpaced"][:2], ["explore", "associate"])
        self.assertEqual(actions["recall"], ["rest", "rest", "associate", "explore"])
        self.assertEqual(actions["busy"], actions["unpaced_busy"])
        self.assertEqual(actions["busy"], ["rest"]*4)
        self.assertEqual(actions["masked_load"][0], "explore")
        self.assertEqual([s["inquiries"] for s in r["paced"]], [0, 0, 1, 1])
        self.assertEqual(r["history"]["action"], "rest")
        self.assertEqual(r["table"]["action"], "check")

    def test_new_work_invalidates_stale_proposal(self):
        db = Ledger(":memory:", attention="paced")
        with closing(db.db):
            db.ingest(event("note", "note", dict(text="test")))
            view = db.snapshot("timer", NOW)
            pending = db.propose(view, decision_for(decision_view(view), "script"), NOW)
            self.assertEqual(pending["action"], "reflect")
            self.assertEqual(db.recent_units(NOW), 0)
            with patch("time.time", return_value=NOW+31):
                append_checks(db, 1, [True]*3)
            self.assertEqual(db.recent_units(NOW), 0)
            self.assertEqual(db.recent_units(NOW+31), 3)
            self.assertEqual(db.settle(pending["id"], NOW+31)["reason"], "superseded_broadcast")
            self.assertEqual(db.recent_units(NOW+31), 3)

    def test_projected_cost_boundary(self):
        db = Ledger(":memory:", attention="paced")
        with closing(db.db), patch("time.time", return_value=NOW):
            append_checks(db, 1, [True]*2)
            db.ingest(event("note", "note", dict(text="sample")))
            step = choose(db, NOW)
            self.assertEqual(step["projected"], {"journal": 3})
            self.assertEqual(step["action"], "reflect")
            self.assertEqual(step["units"], 3)
            db.ingest(event("note", "second", dict(text="another"), subject="other"))
            self.assertEqual(choose(db, NOW)["action"], "rest")

    def test_startup(self):
        with instance("paced") as run:
            db = Ledger(run.state / "control.sqlite3")
            with closing(db.db):
                prepare(db, 10, False)
            run.start(attention="paced", idle_choice=True)
            first = run.candidate(trigger="startup", epoch=2)
            self.assertEqual(first["action"], "rest")
            self.assertEqual(run.receipt(first)["status"], "applied")
            self.assertFalse(run.ask("status")["forecast_inquiries"])


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
