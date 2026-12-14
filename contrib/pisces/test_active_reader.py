"""Check interactive evidence, edit scope and the cost of repeated probes."""

from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

from active_reader import learn, plan
from active_replay import study, training
from blind_plan_replay import EXAMPLES


class ActiveTests(unittest.TestCase):
    def test_branching(self):
        model = learn([[[0],[0,0,0]], [[1],[0,1,0]], [[2],[1,0,0]], [[3],[1,0,1]]])
        for first, second in [(0,1), (1,2)]:
            path = []
            def ask(index):
                path.append(index)
                return first if index == 0 else 1
            self.assertEqual(plan(model, ask, 2)["ops"], [1 if first == 0 else 3])
            self.assertEqual(path, [0,second])

    def test_ambiguous_or_incomplete(self):
        model = learn([[[0],[0]], [[0],[1]], [[1],[1]]])
        self.assertEqual(plan(model, self.fail, 4)["ops"], [])
        model = learn(training(EXAMPLES))
        for budget in range(6):
            path = []
            def ask(index):
                path.append(index)
                return int(index == 0)
            self.assertFalse(plan(model, ask, budget, verify=True)["ops"])
            self.assertLessEqual(len(path), budget)

    @needs_fixture("active-first.json", "active-reader.json")
    def test_interactive(self):
        data = study()
        root = Path(__file__).with_name("evidence")
        self.assertEqual(data, json.loads((root/"active-reader.json").read_text()))
        original = json.loads((root/"active-first.json").read_text())
        for name, record in original.items():
            self.assertEqual(record, data["input_order" if name == "fixed" else name])
        self.assertEqual(data["adaptive"]["questions"], data["fixed"]["questions"])
        self.assertEqual(data["verified"]["questions"], 2*data["adaptive"]["questions"])
        self.assertEqual(data["transient"]["declined"], 640)
        self.assertEqual(data["persistent"]["wrong"], 640)
