"""Check each recorded browser decision against its matched hover observations."""

from archive_fixture import needs_fixture
from collections import Counter
import json
import unittest

from click_intervention import ROOT, states, summarize


@needs_fixture("hover-first.json")
class InterventionTests(unittest.TestCase):
    def test_margins(self):
        arms = states()
        for name in ("observed", "exchanged", "reordered"):
            history = arms[name].outcomes
            self.assertEqual({k: len(v) for k, v in history.items()}, {True: 25, False: 25})
            self.assertEqual(Counter(y for items in history.values() for y in items), {True: 25, False: 25})
        self.assertEqual(arms["observed"].outcomes, arms["reordered"].outcomes)
        self.assertNotEqual(arms["observed"].outcomes, arms["exchanged"].outcomes)

    def test_no_response(self):
        arms = states()
        for name in ("observed", "reordered", "empty"):
            self.assertIsNone(arms[name].choose([0]*6))
        self.assertEqual(arms["exchanged"].choose([0]*6), 0)

    @needs_fixture("click-intervention.json", "hover-held.json")
    def test_archive(self):
        report = json.loads((ROOT / "click-intervention.json").read_text())
        held = json.loads((ROOT / "hover-held.json").read_text())["cases"]
        self.assertEqual(report["documents"], len(held))
        self.assertEqual(summarize(report["cases"]), report["summaries"])
        arms = states()
        for row, source in zip(report["cases"], held, strict=True):
            self.assertEqual(row["doc"], source["doc"])
            self.assertEqual(row["points"], source["points"][:6])
            self.assertEqual(len(row["signals"]), 6)
            self.assertEqual(set(row["outcomes"]), set(arms))
            for name, result in row["outcomes"].items():
                index = arms[name].choose(row["signals"])
                self.assertEqual(index, result["index"])
                if index is None:
                    self.assertIsNone(result["navigation"])
                else:
                    self.assertIs(type(result["navigation"]), bool)
            self.assertEqual(row["outcomes"]["observed"], row["outcomes"]["reordered"])


if __name__ == "__main__":
    unittest.main()
