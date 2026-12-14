from archive_fixture import needs_fixture
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from research_audio import ROOT, question
from research_cycle import investigate
from research_trial import admitted


class ResearchTests(unittest.TestCase):
    @needs_fixture("sound-validation.json")
    def test_gap_depends_on_observations(self):
        rows = json.loads((ROOT / "evidence/sound-validation.json").read_text())["0.94"]["results"]
        self.assertEqual(question(rows)["topic"], "speed")
        rows["speed"] = rows["ordinary"]
        self.assertEqual(question(rows)["topic"], "noisy")
        rows["noisy"] = rows["ordinary"]
        self.assertIsNone(question(rows))

    @needs_fixture("research-empty.json", "research-search.json")
    def test_missing_or_untrusted_source(self):
        record = json.loads((ROOT / "evidence/research-search.json").read_text())
        self.assertEqual(admitted(record), ["resample", "resample_poly"])
        for source in record["search"]["sources"]:
            source["url"] = "https://other.invalid/"
        self.assertEqual(admitted(record), [])
        self.assertFalse(admitted(json.loads((ROOT / "evidence/research-empty.json").read_text())))

    @needs_fixture("research-search.json", "sound-validation.json")
    def test_offline_replay(self):
        with tempfile.TemporaryDirectory() as folder, patch("research_cycle.search") as search:
            result = investigate(Path(folder))
            self.assertEqual(result["decision"], "baseline")
            self.assertEqual(result["followup"]["status"], "candidate_only")
            self.assertEqual(investigate(Path(folder), True)["status"], "already_studied")
            search.assert_not_called()


if __name__ == "__main__":
    unittest.main()
