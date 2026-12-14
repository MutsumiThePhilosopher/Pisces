from archive_fixture import needs_fixture
import json
import unittest

from hover_learning import ROOT, learn


@needs_fixture("hover-first.json")
class HoverTests(unittest.TestCase):
    def setUp(self):
        self.training = json.loads((ROOT / "hover-first.json").read_text())["cases"]

    def test_credit_only_once_and_no_labels(self):
        for row in self.training:
            del row["labels"]
        memory = learn(self.training)
        self.assertEqual(sum(map(len, memory.outcomes.values())),
                         sum(len(set(row["chosen"].values())) for row in self.training))
        self.assertEqual(memory.choose([0, 12]), 1)
        self.assertIsNone(memory.choose([0, 0]))
        for row in self.training:
            row["hits"] = {arm: not success for arm, success in row["hits"].items()}
        self.assertEqual(learn(self.training).choose([0, 12]), 0)

    @needs_fixture("hover-held.json", "document-exploration.json", "idle-document.json")
    def test_out_of_sample(self):
        seen = set(json.loads((ROOT / "document-exploration.json").read_text())["source_hashes"])
        seen.update(row["doc"] for row in json.loads((ROOT / "idle-document.json").read_text())["pages"])
        seen.update(row["document"] for row in self.training)
        memory = learn(self.training)
        held = json.loads((ROOT / "hover-held.json").read_text())["cases"]
        self.assertTrue(held)
        for row in held:
            self.assertNotIn(row["doc"], seen)
            seen.add(row["doc"])
            first = memory.choose(row["signals"][:6])
            self.assertEqual(first, row["chosen"]["six"])
            self.assertEqual(len(row["signals"]), 12 if first is None else 6)
            self.assertEqual(memory.choose(row["signals"]), row["chosen"]["extended"])
            for arm, choice in row["chosen"].items():
                self.assertEqual(choice is None, row["outcomes"][arm] is None)


if __name__ == "__main__":
    unittest.main()
