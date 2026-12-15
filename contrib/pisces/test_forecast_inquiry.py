"""Task creation, revision and abandonment from settled workbench predictions."""

from contextlib import closing
import json
import time
import unittest

from forecast_inquiry import history
from idle_study import study_once
from ledger import Ledger
from prediction_replay import event
from test_replay import instance


def append_checks(db, start, outcomes, subject="source"):
    now = int(time.time())
    for version, found in enumerate(outcomes, start):
        def add(kind, data):
            db.ingest(event(kind, f"{subject}-{kind}-{version}", data, subject=subject, version=version, at=now))
        if version == 1:
            add("grant", {"action": "check", "allowed": True})
            add("health", {"healthy": True})
        add("expectation", {"label": "fixture", "due": now})
        add("lookup", {"found": bool(found), "expected_version": version})
        view = db.snapshot("timer", now)
        assert view["target"]["subject"] == subject and "check" in view["options"]
        candidate = db.propose(view, dict(action="check", model="script", reason="sample"), now)
        assert db.settle(candidate["id"], now)["status"] == "applied"
        if not found:
            add("confirmation", {"expected_version": version})


def wake(db, token):
    study_once(db, int(time.time()), dict(action="research", status="proposed", candidate=token))


class InquiryTests(unittest.TestCase):
    def test_outcomes(self):
        result = {}
        for name, first, second in (("persistent", [1]*6, [1]*6), ("reversal", [1]*6, [0]*6),
                                    ("alternating", [0,1]*3, [0,1]*3), ("mixed", [1]*6, [1,0]*3),
                                    ("tie", [1]*6, [1,0,0,0,0,0])):
            db = Ledger(":memory:")
            with closing(db.db):
                append_checks(db, 1, first)
                wake(db, "open")
                initial, = history(db)
                self.assertEqual(initial["state"], "waiting")
                append_checks(db, 7, second[:5])
                wake(db, "partial")
                self.assertEqual(history(db), [initial])
                append_checks(db, 12, second[-1:])
                wake(db, "finish")
                wake(db, "finish")
                final, original = history(db)
                self.assertFalse(set(final["refs"]) & set(original["refs"]))
                result[name] = {k: final[k] for k in ("method", "state", "original_errors", "trial_errors")}
        print(json.dumps(result))
        self.assertEqual(result["persistent"]["state"], "replicate")
        self.assertEqual(result["reversal"]["state"], "abandon")
        self.assertEqual(result["alternating"]["method"], "alternate")
        self.assertEqual(result["mixed"]["state"], "abandon")
        self.assertEqual(result["tie"]["state"], "inconclusive")

    def test_lost_context(self):
        db = Ledger(":memory:")
        with closing(db.db):
            append_checks(db, 1, [1]*6)
            wake(db, "open")
            append_checks(db, 7, [1]*128)
            wake(db, "late")
            final, initial = history(db)
            self.assertEqual(final["state"], "lost_context")
            self.assertEqual(final["refs"], [])
            self.assertEqual(initial["state"], "waiting")

    def test_scope_and_load(self):
        db = Ledger(":memory:")
        with closing(db.db):
            append_checks(db, 1, [1]*3)
            append_checks(db, 1, [1]*3, "another")
            wake(db, "separate")
            self.assertFalse(history(db))
            append_checks(db, 4, [1]*3)
            db.ingest(event("resource", "busy", {"cpu_busy_pct": 89}, subject="local-host", at=int(time.time())))
            wake(db, "busy")
            self.assertFalse(history(db))

    def test_no_problem(self):
        db = Ledger(":memory:")
        with closing(db.db):
            append_checks(db, 1, [0]*6)
            wake(db, "healthy")
            self.assertFalse(history(db))

    def test_restart(self):
        with instance("forecast-inquiry") as run:
            path = run.state / "control.sqlite3"
            db = Ledger(path)
            with closing(db.db):
                append_checks(db, 1, [1]*6)
            run.start(idle_study=True)
            initial, = run.wait(lambda s: s["forecast_inquiries"])
            run.kill()
            db = Ledger(path)
            with closing(db.db):
                append_checks(db, 7, [0]*6)
            run.start(idle_study=True)
            final, old = run.wait(lambda s: s["forecast_inquiries"] if len(s["forecast_inquiries"]) == 2 else None)
            self.assertEqual(old, initial)
            self.assertEqual(final["state"], "abandon")
            self.assertEqual(final["origin"], initial["trigger"])
            self.assertEqual(len(run.ask("status")["effects"]), 12)


if __name__ == "__main__":
    unittest.main()
