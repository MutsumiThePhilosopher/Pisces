"""Attribution requires action records and pixel evidence from both conditions."""
from archive_fixture import needs_fixture
import unittest

import numpy as np

from agency import Agency


class AgencyTests(unittest.TestCase):
    def learn(self, side, budget=25):
        self.blank = np.zeros((32,64,3),np.uint8)
        model = Agency(23, budget)
        for _ in range(12):
            request = model.propose(self.blank)
            image = self.blank.copy()
            image[:10,16:26] = 255
            if request["act"]:
                image[:10,side:side+10] = 255
            model.observe("acknowledged" if request["act"] else "waited", image)
        return model

    def test_identical_present(self):
        for side in (0, 48):
            model = self.learn(side)
            self.assertEqual(model.propose(self.blank)["predicted"], (0,side//16))
            self.assertEqual(model.observe("outcome_unknown", self.blank), "unknown")
            self.assertIsNone(model.expected)

    def test_uncontrolled_and_budget(self):
        model = self.learn(0)
        for i in range(13):
            request = model.propose(self.blank)
            result = model.observe("acknowledged" if request["act"] else "waited", 255-self.blank)
            if result == "prediction_failed":
                self.assertFalse(request["act"])
                break
        self.assertIsNone(model.expected)
        self.assertEqual(result, "prediction_failed")
        self.assertIsNone(self.learn(0,12).propose(self.blank))

    def test_control_only(self):
        model = Agency(44,24)
        image = np.zeros((16,16,3), np.uint8)
        for _ in range(24):
            request = model.propose(image)
            self.assertIsNone(request["predicted"])
            model.observe("acknowledged" if request["act"] else "waited", 255-image)
        self.assertIsNone(model.expected)

    @needs_fixture("agency.json")
    def test_real_browser_controls(self):
        import json
        from pathlib import Path
        from agency_replay import run
        rows = json.loads(json.dumps(run()))
        self.assertEqual(rows, json.loads((Path(__file__).with_name("evidence")/"agency.json").read_text()))
        for row in rows:
            if row["mode"] in ("remapped", "stable"):
                self.assertEqual(row["final"], [0, row["target"]])
            else:
                self.assertIsNone(row["final"])
            if row["mode"] == "independent":
                self.assertFalse(row["changes"][-1]["act"])
                self.assertEqual(row["changes"][-1]["outcome"], "prediction_failed")
            if row["mode"] == "disconnected":
                self.assertEqual(row["forecasts"], 0)
