"""Delivery time and event source time must remain distinct."""

from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import unittest

from arrival_replay import NOW, PRACTICE, event, experiment, register, replay
from ledger import Ledger


class ArrivalTests(unittest.TestCase):
    def test_unchanged_source_history_different_observations(self):
        immediate = [(0, 0) if lag is not None else None for lag in PRACTICE]
        for history, expected in ((immediate, 0), (PRACTICE, None)):
            self.assertEqual(replay("received", history, (0, 10))["checked"], expected)
            self.assertEqual(replay("coverage", history, (0, 10))["checked"], 0)
        self.assertEqual(replay("received", PRACTICE, None)["checked"], 15)

    @needs_fixture("arrival-replay.json")
    def test_pilot_and_fixed_comparison(self):
        path = Path(__file__).parent / "evidence" / "arrival-replay.json"
        self.assertEqual(json.loads(json.dumps(experiment())), json.loads(path.read_text()))

    def test_cannot_fill_old_clocks_with_source_times(self):
        db = Ledger(":memory:", timing="received")
        with closing(db.db):
            version = register(db, PRACTICE, clock=False)
            self.assertEqual(db.snapshot("timer", NOW)["timing"]["reason"], "unrecorded_arrival")
            db.ingest(event("expectation", "second", dict(label="Other", due=NOW+60),
                            version=version+1), received_at=NOW+10)
            self.assertIsNone(db.snapshot("timer", NOW+60)["timing"]["p_missing"])

    def test_late_first_delivery_is_not_backdated_on_retry(self):
        db = Ledger(":memory:", timing="received")
        with closing(db.db):
            register(db, PRACTICE, late_registration=34)
            key = db.facts("calendar-source")["expectation"]
            self.assertEqual(db.ingest(key, received_at=NOW+20)["status"], "duplicate")
            view = db.snapshot("timer", NOW+20)
            self.assertEqual(view["timing"]["reason"], "late_registration")
            self.assertEqual(view["target"]["at"], NOW-30)
            row, = db.db.execute("""SELECT body FROM audit WHERE kind='event'
                                  AND json_extract(body,'$.id')='current'""")
            self.assertEqual(json.loads(row[0])["received_at"], NOW+4)
            with self.assertRaises(ValueError):
                db.ingest(dict(key, received_at=NOW-10))

    def test_outage_and_restart_are_not_learned_as_silence(self):
        db = Ledger(":memory:", timing="received")
        with closing(db.db):
            register(db, PRACTICE)
            db.ingest(event("health", "outage", dict(healthy=False), version=2, at=NOW-4),
                      received_at=NOW)
            view = db.snapshot("timer", NOW)
            self.assertNotIn("check", view["options"])
            db.ingest(event("health", "recovered", dict(healthy=True), version=3, at=NOW+1),
                      received_at=NOW+3)
            self.assertIsNone(db.snapshot("timer", NOW+15)["timing"]["p_missing"])
            with db.db:
                db.audit("controller_resume", gap=dict(last_record=NOW+12, resumed_at=NOW+14))
            self.assertEqual(db.snapshot("timer", NOW+15)["timing"]["reason"], "controller_gap")

    def test_no_training_on_hidden_truth_or_private_reports(self):
        db = Ledger(":memory:", timing="received")
        with closing(db.db):
            v = register(db, PRACTICE)
            before = db.snapshot("timer", NOW)
            db.ingest(event("lookup", "hidden", dict(found=True, expected_version=v)), received_at=NOW)
            db.ingest(dict(event("confirmation", "private", dict(expected_version=v), version=v),
                           visible_to=["other"]), received_at=NOW)
            self.assertEqual(db.snapshot("timer", NOW), before)
            seq = list(db.db.execute("SELECT * FROM audit WHERE body LIKE '%private%' OR body LIKE '%hidden%'"))
            self.assertFalse(seq)
