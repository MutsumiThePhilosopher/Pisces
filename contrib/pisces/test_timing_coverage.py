"""Compare silence under healthy source labels with and without journal gaps."""

from contextlib import closing, ExitStack
import json
from pathlib import Path
import tempfile
import time
import unittest

from cognition import decision_for
from continuity import resume
from ledger import Ledger
from test_replay import instance
from timing import interrupted
from timing_replay import LATE_HISTORY, NOW, event, seed


def case(mode, bounds):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"ledger.db"
        db = Ledger(path, timing=mode)
        with ExitStack() as resources:
            resources.callback(db.db.close)
            resume(db, None, bounds[0] if bounds else NOW-2000)
            seed(db, LATE_HISTORY)
            if bounds:
                resources.close()
                db = Ledger(path, timing=mode)
                resources.callback(db.db.close)
                resume(db, None, bounds[1])
            view = db.snapshot("timer", NOW)
            decision = decision_for(view, "script")
            proposal = db.propose(view, decision, NOW)
            receipt = db.settle(proposal["id"], NOW)
            return dict(timing=view["timing"], action=receipt["action"], status=receipt["status"],
                        options=view["options"])


def experiment():
    return {name: {mode: case(mode, bounds) for mode in ("change-point", "coverage")}
            for name, bounds in (("continuous", None), ("current", (NOW-8, NOW-2)),
                                 ("old", (NOW-126, NOW-121)), ("between", (NOW-70, NOW-60)),
                                 ("reversed", (NOW-2, NOW-8)))}


class CoverageTests(unittest.TestCase):
    def test_paired(self):
        data = experiment()
        for case_name in ("continuous", "between"):
            self.assertEqual(data[case_name]["change-point"], data[case_name]["coverage"])
        for case_name in ("current", "reversed"):
            pair = data[case_name]
            old, new = pair["change-point"], pair["coverage"]
            self.assertEqual(old["options"], new["options"])
            self.assertEqual((old["action"], new["action"]), ("rest", "check"))
            self.assertIsNone(new["timing"]["p_missing"])
            self.assertEqual(new["timing"]["reason"], "controller_gap")
        old = data["old"]["coverage"]["timing"]
        self.assertEqual(old["censored"], 1)
        self.assertNotIn("prior-6", [r["event"] for r in old["support"]])

    def test_edges(self):
        for start in (None, 5, 10):
            gaps = [dict(last_record=start, resumed_at=10)]
            self.assertTrue(interrupted(gaps, 10, 12))
            self.assertFalse(interrupted(gaps, 11, 12))
        self.assertTrue(interrupted([dict(last_record=None, resumed_at=10)], 1, 2))

    def test_offline_and_recovery(self):
        db = Ledger(":memory:", timing="coverage")
        with closing(db.db):
            seed(db, LATE_HISTORY, current_healthy=False)
            view = db.snapshot("timer", NOW)
            self.assertNotIn("check", view["options"])
            db.ingest(event("health", "restored", dict(healthy=True), at=NOW+2, version=3))
            self.assertIsNone(db.snapshot("timer", NOW+15)["timing"]["p_missing"])
            db.ingest(event("expectation", "fresh", dict(label="fresh", due=NOW+120), at=NOW+90, version=8))
            forecast = db.snapshot("timer", NOW+120)["timing"]
            self.assertEqual(forecast["state"], "observed_absence")
            self.assertEqual(forecast["censored"], 1)

    def test_oldest_reversed_bounds(self):
        db = Ledger(":memory:", timing="coverage")
        with closing(db.db):
            seed(db, LATE_HISTORY)
            with db.db:
                db.audit("controller_resume", gap=dict(last_record=NOW, resumed_at=NOW-200))
                for _ in range(64):
                    db.audit("controller_resume", gap=dict(last_record=NOW-200, resumed_at=NOW-199))
            self.assertEqual(db.snapshot("timer", NOW)["timing"]["reason"], "controller_gap")

    def test_native_gap(self):
        with instance("coverage") as run:
            path = run.state/"control.sqlite3"
            now = int(time.time())
            db = Ledger(path)
            with closing(db.db):
                resume(db, None, now-10)
                seed(db, LATE_HISTORY, due=now-1)
            run.start(timing="coverage")
            choice = run.candidate(trigger="startup", expectation="current")
            self.assertEqual(choice["timing"]["reason"], "controller_gap")
            self.assertEqual(choice["action"], "check")
            self.assertEqual(run.receipt(choice)["status"], "applied")


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
