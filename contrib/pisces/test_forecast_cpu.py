"""Measure process time during local proposals and mask just the estimate."""
from contextlib import closing
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from attention import decision_view
from cognition import decision_for
from ledger import Ledger
from prediction_replay import NOW, event
from test_replay import instance


def note(db, version, *, at=NOW):
    db.ingest(event("note", f"note-{version}", dict(text="sample"), version=version, at=at))


def choose(db, now, burn_ns=0):
    snapshot = db.snapshot("timer", now)
    view = decision_view(snapshot)
    candidate = db.propose(snapshot, decision_for(view, "script"), now)
    end = time.process_time_ns() + burn_ns
    while time.process_time_ns() < end:
        pass
    receipt = db.settle(candidate["id"], now)
    assert receipt["status"] == "applied"
    return receipt


def experiment(burn_ns):
    db = Ledger(":memory:", attention="forecast-cpu")
    with closing(db.db):
        costs = []
        for version in (1, 2):
            note(db, version)
            receipt = choose(db, NOW, burn_ns)
            assert receipt["action"] == "reflect"
            costs.append(receipt["controller_cpu_ns"])
        note(db, 3)
        time.sleep(.35)
        reading = db.resource(NOW+1)
        assert reading["origin"] == "controller_process"
        with patch.object(db, "resource", return_value=reading):
            snapshot = db.snapshot("timer", NOW+1)
            estimate = snapshot["forecasts"]["reflect"]["cpu_forecast"]
            assert len(estimate["refs"]) == 2
            assert "refs" not in json.dumps(decision_view(snapshot))
            with patch.object(db, "forecast_cpu"):
                masked = db.snapshot("timer", NOW+1)
            assert masked["options"] == snapshot["options"]
            receipt = choose(db, NOW+1)
            return dict(costs_ns=costs, estimate_ns=estimate["median_ns"], sampled_pct=reading["cpu_busy_pct"],
                        action=receipt["action"], masked=decision_for(decision_view(masked), "script")["action"],
                        observed_ns=receipt["controller_cpu_ns"], error_ns=receipt.get("cpu_error_ns"))


class ForecastCPU(unittest.TestCase):
    def test_intervention(self):
        report = [experiment(ns) for ns in (0, 40_000_000)]
        print(json.dumps(report))
        cheap, costly = report
        self.assertEqual([r["masked"] for r in report], ["reflect", "reflect"])
        self.assertEqual([r["action"] for r in report], ["reflect", "rest"])
        self.assertGreaterEqual(min(costly["costs_ns"]), 40_000_000)
        self.assertIsNone(costly["error_ns"])
        self.assertEqual(cheap["error_ns"], cheap["observed_ns"]-cheap["estimate_ns"])

    def test_expiry_restart_and_rejections(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"db"
            db = Ledger(path, attention="forecast-cpu")
            with closing(db.db):
                note(db, 1)
                choose(db, NOW)
                view = db.snapshot("timer", NOW)
                pending = db.propose(view, decision_for(decision_view(view), "script"), NOW)
                note(db, 2)
                self.assertEqual(db.settle(pending["id"], NOW)["status"], "rejected")
                self.assertNotIn("cpu_forecast", db.snapshot("timer", NOW)["forecasts"]["reflect"])
                choose(db, NOW)
                for offset, expected in [(-1, False), (60, True), (61, False)]:
                    forecasts = db.snapshot("timer", NOW+offset)["forecasts"]
                    self.assertEqual("cpu_forecast" in forecasts["reflect"], expected)
                    self.assertNotIn("cpu_forecast", forecasts["associate"])
            db = Ledger(path, attention="forecast-cpu")
            with closing(db.db):
                self.assertNotIn("cpu_forecast", db.snapshot("timer", NOW)["forecasts"]["reflect"])

    def test_native(self):
        with instance("forecast-cpu") as run:
            run.start(attention="forecast-cpu")
            receipt = run.receipt(run.candidate(trigger="startup"))
            self.assertGreater(receipt["controller_cpu_ns"], 0)


if __name__ == "__main__":
    print(json.dumps([experiment(ns) for ns in (0, 40_000_000)], indent=2))
