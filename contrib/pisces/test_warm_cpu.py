"""Check transfer of completed durations across one ledger restart."""
from contextlib import closing
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from attention import decision_view
from cognition import decision_for
from ledger import Ledger
from prediction_replay import NOW
from test_forecast_cpu import choose, note
from test_replay import instance


def trial(old, new, *, mode="warm-cpu", offset=1, skip=False):
    with tempfile.TemporaryDirectory() as root:
        path = Path(root)/"control.sqlite3"
        db = Ledger(path, attention=mode)
        with closing(db.db):
            costs = []
            for version, burn in enumerate(old, 1):
                note(db, version)
                costs.append(choose(db, NOW, burn)["controller_cpu_ns"])
        if skip:
            Ledger(path).db.close()
        db = Ledger(path, attention="warm-cpu")
        with closing(db.db):
            # Only the earlier epoch uses the old clock. Fresh notes are visible now.
            now = NOW + offset
            note(db, 3, at=now)
            first = db.snapshot("startup", now)
            assert "cpu_forecast" not in first["forecasts"]["reflect"]
            current = choose(db, now, new)
            assert current["action"] == "reflect"
            note(db, 4, at=now)
            view = db.snapshot("timer", now)
            estimate = view["forecasts"]["reflect"].get("cpu_forecast", {})
            assert "cpu_forecast" not in view["forecasts"]["associate"]
            assert "refs" not in json.dumps(decision_view(view))
            with patch.object(db, "forecast_cpu"):
                masked = decision_for(decision_view(db.snapshot("timer", now)), "script")
            settled = choose(db, now)
            note(db, 5, at=now)
            later = db.snapshot("timer", now)["forecasts"]["reflect"].get("cpu_forecast", {})
            expired = db.snapshot("timer", NOW+61)["forecasts"]["reflect"].get("cpu_forecast", {})
            return dict(old_ns=costs, new_ns=current["controller_cpu_ns"],
                        prior=estimate.get("previous_epoch"), samples=len(estimate.get("refs", [])),
                        median_ns=estimate.get("median_ns"), action=settled["action"], masked=masked["action"],
                        error_ns=settled.get("cpu_error_ns"), observed_ns=settled["controller_cpu_ns"],
                        next_samples=len(later.get("refs", [])), prior_at_61=expired.get("previous_epoch"))


HIGH = 35_000_000


def study():
    return {name: trial(pair, new) for name, pair, new in (
        ("stable_high", [HIGH, HIGH], HIGH), ("stable_low", [0, 0], 0),
        ("drop", [HIGH, HIGH], 0), ("rise", [0, 0], HIGH), ("split", [0, HIGH], HIGH))}


class WarmCPU(unittest.TestCase):
    def test_transfer(self):
        rows = study()
        high, low = rows["stable_high"], rows["stable_low"]
        self.assertEqual((high["masked"], high["action"]), ("reflect", "rest"))
        self.assertIsNone(high["error_ns"])
        self.assertEqual(low["action"], "reflect")
        self.assertEqual(low["error_ns"], low["observed_ns"]-low["median_ns"])
        self.assertEqual(low["next_samples"], 2)
        for row in (high, low):
            self.assertEqual((row["prior"], row["samples"]), (1, 3))
            self.assertEqual(row["median_ns"], sorted(row["old_ns"]+[row["new_ns"]])[1])
            self.assertIsNone(row["prior_at_61"])
        for name in ("rise", "drop", "split"):
            self.assertEqual((rows[name]["samples"], rows[name]["action"]), (0, "reflect"))

    def test_scope(self):
        for option in (dict(mode="forecast-cpu"), dict(skip=True), dict(offset=61), dict(offset=-1)):
            with self.subTest(option=option):
                self.assertEqual(trial([0, 0], 0, **option)["samples"], 0)
        self.assertEqual(trial([0, 0], 0, offset=60)["samples"], 3)

    def test_native_restart(self):
        with instance("warm-cpu") as run:
            for epoch in (1, 2):
                run.start(attention="warm-cpu")
                candidate = run.candidate(trigger="startup", epoch=epoch)
                self.assertNotIn("cpu_forecast", candidate["prediction"])
                self.assertGreater(run.receipt(candidate)["controller_cpu_ns"], 0)
                current = [candidate["id"]] if candidate["action"] == "reflect" else []
                if epoch == 1:
                    previous = []
                for version in (2*epoch-1, 2*epoch):
                    key = f"entry-{version}"
                    run.event("note", key, {"text": "sample"}, version=version)
                    choice = run.candidate(epoch=epoch, memory_refs=[key], action="reflect")
                    self.assertEqual(run.receipt(choice)["status"], "applied")
                    if len(current) == 1 and previous:
                        forecast = choice["prediction"]["cpu_forecast"]
                        self.assertEqual(forecast["previous_epoch"], 1)
                        self.assertEqual(forecast["refs"], current + previous[::-1])
                    elif len(current) >= 2:
                        forecast = choice["prediction"]["cpu_forecast"]
                        self.assertNotIn("previous_epoch", forecast)
                        self.assertEqual(forecast["refs"], current[::-1])
                    else:
                        self.assertNotIn("cpu_forecast", choice["prediction"])
                    current.append(choice["id"])
                if epoch == 1:
                    previous = current
                    run.kill()


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
