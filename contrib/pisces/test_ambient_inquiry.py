from archive_fixture import needs_fixture
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

import ambient_inquiry as inquiry


@needs_fixture("ambient-validation.json")
class InquiryTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(inquiry.SOURCE.read_bytes())

    @needs_fixture("ambient-inquiry.json")
    def test_replay(self):
        report = inquiry.investigate(self.data)
        report["source"] = sha256(inquiry.SOURCE.read_bytes()).hexdigest()
        self.assertEqual(report, json.loads(inquiry.SOURCE.with_name("ambient-inquiry.json").read_bytes()))
        self.assertEqual(report["status"], "supported_on_fixture")

    def test_stop(self):
        with patch.object(inquiry, "discover") as docs:
            self.assertEqual(inquiry.investigate(self.data, 15)["status"], "stop")
            for row in self.data.values():
                row["adaptive"]["counts"] = {"correct": 20, "unknown": 4}
            self.assertEqual(inquiry.investigate(self.data)["status"], "stop")
            docs.assert_not_called()

    def test_unavailable(self):
        with patch.object(inquiry, "discover", return_value={"sources": {}}):
            self.assertEqual(inquiry.investigate(self.data)["status"], "unresolved")

    def test_no_arbitrary_filters(self):
        with patch.object(inquiry, "ffmpeg") as run:
            with self.assertRaises(ValueError):
                inquiry.transform("afwtdn,volume=4", b"")
            run.assert_not_called()

    def test_no_gain_stops_before_validation(self):
        row = dict(errors=0, correct=7, counts={"novel": 5})
        with patch.object(inquiry, "discover", return_value={"sources": {"afftdn": {}}}), \
                patch.object(inquiry, "compare", return_value=dict(raw=row, afftdn=row)) as trial:
            self.assertEqual(inquiry.investigate(self.data)["status"], "unresolved")
            self.assertEqual(trial.call_count, 1)

    def test_adverse_validation(self):
        base = dict(errors=0, correct=7, counts={"novel": 5})
        good = dict(raw=base, afftdn=dict(base, correct=16))
        bad = dict(raw=base, afftdn=dict(base, correct=16, errors=1))
        with patch.object(inquiry, "discover", return_value={"sources": {"afftdn": {}}}), \
                patch.object(inquiry, "compare", side_effect=[good, good, bad, good]):
            self.assertEqual(inquiry.investigate(self.data)["status"], "unresolved")
