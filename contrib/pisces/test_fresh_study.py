"""Check a clean installation, then a single available source, without archived results."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import idle_study
from independent import allocate
from ledger import Ledger
from prediction_replay import NOW


class FreshStudy(unittest.TestCase):
    def test_no_reference_does_not_consume_meaningful_work(self):
        with TemporaryDirectory() as folder:
            db = Ledger(":memory:")
            self.addCleanup(db.db.close)
            with patch.object(idle_study, "EVIDENCE", Path(folder)/"absent"):
                self.assertEqual(list(idle_study.observations()), [])
                self.assertEqual(allocate(db, NOW, "shared", 0, {}, self.fail)["action"], "rest")
                seen = []
                def check(slot):
                    seen.append(slot)
                    return True
                actual = allocate(db, NOW+1, "shared", 1, {0: 3}, check)
                self.assertEqual((actual["action"], actual["applied"], seen), ("check", True, [0]))
                self.assertFalse(actual["study_available"])
                self.assertEqual(idle_study.recent(db), [])

    def test_one_later_reference_is_available_once(self):
        db = Ledger(":memory:")
        self.addCleanup(db.db.close)
        with TemporaryDirectory() as folder, patch.object(idle_study, "EVIDENCE", Path(folder)):
            def wake(tick):
                idle_study.study_once(db, NOW+tick, dict(action="research", status="proposed", candidate=str(tick)))
            wake(0)
            self.assertFalse(idle_study.recent(db))
            data = {"cases": [dict(document="guide", answer="blue", expected="blue", without_history="green")]}
            (Path(folder)/"attention-transfer.json").write_text(json.dumps(data))
            wake(1)
            wake(2)
            row, = idle_study.recent(db)
            self.assertEqual((row["topic"],row["wins"],row["losses"]), ("reading/history",1,0))
            self.assertEqual(row["finding"], "unresolved")

    def test_missing_is_distinct_from_corrupt(self):
        with TemporaryDirectory() as folder, patch.object(idle_study, "EVIDENCE", Path(folder)):
            resource = Path(folder)/"document-exploration.json"
            resource.write_text("incomplete")
            with self.assertRaises(json.JSONDecodeError):
                list(idle_study.document_observations())
