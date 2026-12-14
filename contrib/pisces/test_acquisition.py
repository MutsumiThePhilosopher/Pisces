from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import unittest

from acquisition import explain
from acquisition_replay import experiment
from autobiography import episodes, reconsider
from ledger import Ledger
from prediction_replay import NOW, SUBJECT, event, seed
from test_memory_link import missed, propose
from test_replay import instance


class AcquisitionTests(unittest.TestCase):
    def test_note_and_hidden_lookup_are_not_a_memory_of_checking(self):
        db = Ledger(":memory:")
        with closing(db.db):
            seed(db, (), label="sensitive label")
            db.ingest(event("note", "note", dict(text="private: confirmed")))
            db.ingest(event("lookup", "hidden", dict(found=True, expected_version=1)))
            db.ingest(dict(event("confirmation", "elsewhere", dict(expected_version=1)), visible_to=["other"]))
            candidate = propose(db, NOW)
            view = explain(db, SUBJECT, NOW)
            self.assertEqual(view["status"], "unknown")
            self.assertFalse(view["observations"])
            self.assertNotIn("sensitive", json.dumps(view))
            self.assertNotIn("private", json.dumps(view))
            db.settle(candidate["id"], NOW+1)
            check = explain(db, SUBJECT, NOW+1)
            self.assertEqual([check["first_basis"], check["first_learned_at"]], ["check", NOW+1])
            db.ingest(event("confirmation", "later", dict(expected_version=1), at=NOW-1), received_at=NOW+6)
            both = explain(db, SUBJECT, NOW+6)
            self.assertEqual(both["first_basis"], "check")
            self.assertEqual([r["kind"] for r in both["observations"]], ["check", "report"])
            self.assertEqual(both["observations"][0], check["observations"][0])

    def test_source_time_and_acquisition(self):
        db = missed()
        with closing(db.db):
            past = list(episodes(db))
            db.ingest(event("confirmation", "reply", dict(expected_version=1), at=NOW-1), received_at=NOW+9)
            self.assertEqual(explain(db, SUBJECT, NOW+1)["status"], "unknown")
            self.assertIsNone(reconsider(db, past, NOW+1))
            after = explain(db, SUBJECT, NOW+9)
            self.assertEqual(after["first_learned_at"], NOW+9)
            self.assertEqual(after["observations"][-1]["source_at"], NOW-1)
            memory = reconsider(db, past, NOW+9)
            self.assertEqual(memory["report_time"], "before_check")
            self.assertEqual(memory["learned_at"], NOW+9)
            self.assertEqual(memory["learned_epoch"], 1)
            proposed = propose(db, NOW+10)
            self.assertEqual(db.settle(proposed["id"], NOW+11)["status"], "applied")
            self.assertEqual(explain(db, SUBJECT, NOW+11), after)

    def test_first_evidence_survives_retry_but_not_rescheduling(self):
        db = missed()
        with closing(db.db):
            db.ingest(event("confirmation", "initial", dict(expected_version=1)), received_at=NOW+4)
            db.ingest(event("confirmation", "repeat", dict(expected_version=1), version=2), received_at=NOW+20)
            self.assertEqual(explain(db, SUBJECT, NOW+22)["first_learned_at"], NOW+4)
            db.ingest(event("expectation", "next", dict(label="new", due=NOW+405), version=2, at=NOW+23))
            result = explain(db, SUBJECT, NOW+23)
            self.assertFalse(result["observations"])
            self.assertEqual(result["status"], "unknown")
            self.assertEqual(result["expectation"]["id"], "next")

    def test_missing_receipt_clock_remains_unknown(self):
        db = missed()
        with closing(db.db):
            db.ingest(event("confirmation", "historical", dict(expected_version=1)))
            view = explain(db, SUBJECT, NOW+5)
            self.assertEqual(view["first_basis"], "report")
            self.assertIsNone(view["first_learned_at"])
            self.assertIsNone(view["observations"][1]["epoch"])

    @needs_fixture("acquisition.json")
    def test_native_reopen(self):
        data = experiment()
        self.assertEqual(data["conditions"], ["no_appointment"]*3)
        self.assertEqual(data["report_while_pending"]["basis"], "report")
        self.assertEqual(data["found_by_check"]["basis"], "check")
        self.assertEqual(data["after_miss"]["status"], "unknown")
        self.assertEqual(data["report_after_restart"]["basis"], "report")
        self.assertEqual(data, json.loads((Path(__file__).parent/"evidence/acquisition.json").read_bytes()))

    def test_access_mode(self):
        with instance("history-disabled") as run:
            run.start()
            with self.assertRaisesRegex(ValueError, "disabled"):
                run.ask("how-known", subject=SUBJECT)
