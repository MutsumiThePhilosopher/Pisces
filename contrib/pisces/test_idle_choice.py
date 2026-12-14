"""Observe unattended native choices with no new task or message at startup."""

from contextlib import closing
import json
import time
import unittest

from forecast_inquiry import history, offer, plan
from ledger import Ledger
from prediction_replay import event
from test_forecast_inquiry import append_checks
from test_replay import instance


def native(count, enabled, groups=1):
    with instance("idle-choice-"+str(count)+"-"+str(enabled)+"-"+str(groups)) as run:
        db = Ledger(run.state / "control.sqlite3")
        with closing(db.db):
            for group in range(groups):
                append_checks(db, 1, [1]*(count//groups), subject=f"source-{group}")
        run.start(idle_choice=enabled)
        candidate = run.candidate(trigger="startup", epoch=2)
        receipt = run.receipt(candidate)
        view = run.ask("status")
        assert len(view["effects"]) == count and receipt["status"] == "applied"
        assert view["condition"] == "no_appointment" and not view["notes"]
        if receipt["action"] == "explore":
            inquiry, = view["forecast_inquiries"]
            assert inquiry["trigger"] == candidate["id"] and inquiry["state"] == receipt["inquiry_state"]
        return dict(checks=count, groups=groups, alternatives=sorted(candidate["alternatives"]),
                    action=receipt["action"], units=receipt["internal_units"],
                    inquiries=len(view.get("forecast_inquiries", [])), options=view["options"])


class ChoiceTests(unittest.TestCase):
    def test_native(self):
        result = [native(n, True) for n in (0, 1, 2, 6)]
        baseline = native(6, False)
        split = [native(6, True, groups) for groups in (2, 6)]
        print(json.dumps(dict(choice=result, fixed=baseline, split=split)))
        self.assertEqual([r["action"] for r in split], ["associate", "reflect"])
        self.assertEqual([r["action"] for r in result], ["rest", "reflect", "associate", "explore"])
        self.assertEqual([r["units"] for r in result], [0, 1, 1, 1])
        self.assertTrue(all(r["options"] == baseline["options"] for r in result))
        self.assertEqual(baseline["action"], "rest")

    def test_settlement(self):
        for change in ("busy", "appointment", "duplicate", "changed"):
            db = Ledger(":memory:")
            with closing(db.db):
                db.idle_choice = True
                append_checks(db, 1, [1]*6)
                now = int(time.time())
                view = db.snapshot("timer", now)
                view["inquiry"] = offer(plan(db, now))
                view["forecasts"]["explore"] = dict(external="unchanged", internal_units=1)
                def propose():
                    return db.propose(view, dict(action="explore", model="script", reason="trial"), now)["id"]
                first = propose()
                if change == "busy":
                    db.ingest(event("resource", "busy", {"cpu_busy_pct": 91}, subject="local-host", at=now))
                elif change == "appointment":
                    db.ingest(event("expectation", "urgent", {"label": "new", "due": now}, at=now))
                elif change == "changed":
                    append_checks(db, 7, [1])
                else:
                    second = propose()
                    original = db.settle(first, now)
                    self.assertEqual(db.settle(first, now), original)
                    self.assertEqual(db.settle(second, now)["reason"], "inquiry_changed")
                    self.assertEqual(len(history(db)), 1)
                    continue
                self.assertEqual(db.settle(first, int(time.time()))["status"], "rejected")
                self.assertFalse(history(db))


if __name__ == "__main__":
    unittest.main()
