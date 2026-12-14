from archive_fixture import needs_fixture
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from practice_audit import audit, classify

EVIDENCE = Path(__file__).with_name("evidence")


@needs_fixture("practice-panels", "practice-audit.json")
class AuditTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = shutil.copytree(EVIDENCE/"practice-panels", Path(tmp.name)/"trial")
        self.path = self.root/"records.json"
        self.data = json.loads(self.path.read_bytes())

    def test_frozen(self):
        self.assertEqual(audit(self.root), json.loads((EVIDENCE/"practice-audit.json").read_bytes()))

    def test_duplicate_or_missing(self):
        batches = self.data["batches"]
        for bad in (batches[:-1], batches+[batches[0]], batches[:-1]+[batches[0]]):
            self.path.write_text(json.dumps(dict(self.data, batches=bad)))
            with self.assertRaises(ValueError):
                audit(self.root)

    def test_split(self):
        self.data["batches"][0]["key"] = "original-RHYTHMS-420"
        self.path.write_text(json.dumps(self.data))
        with self.assertRaises(ValueError):
            audit(self.root)

    def test_unpaired(self):
        path = self.root/"filtered-EXTRA-35809-before.png"
        with Image.open(path) as im:
            im.putpixel((0, 0), (0, 0, 0))
            im.save(path)
        with self.assertRaises(ValueError):
            audit(self.root)

    def test_no_effect(self):
        key = "filtered-EXTRA-35809"
        shutil.copyfile(self.root/f"{key}-before.png", self.root/f"{key}-after.png")
        scores = audit(self.root)["totals"]["filtered"]
        self.assertEqual((scores["success"], scores["missing_effect"]), (40, 8))

    def test_event_offset(self):
        row = dict(points=[[120, 44]], pick=0, events=[[120, 44]])
        self.assertEqual(classify(row, 1, 1, True), "delivery_error")
        row["pick"] = None
        with self.assertRaises(ValueError):
            classify(row, 1, 1, False)

    @needs_fixture("practice-repeat")
    def test_repeat(self):
        repeat = EVIDENCE/"practice-repeat"
        for path in repeat.glob("*.png"):
            shutil.copyfile(path, self.root/path.name)
        second = audit(self.root)
        self.assertEqual(second, json.loads((repeat/"report.json").read_bytes()))
        first = json.loads((EVIDENCE/"practice-audit.json").read_bytes())
        self.assertNotEqual(first.pop("evidence"), second.pop("evidence"))
        self.assertEqual(first, second)
