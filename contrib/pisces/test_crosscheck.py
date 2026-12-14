"""Check three-probe resolution, insufficient evidence and correlated failure."""
from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

from active_reader import learn, plan
from active_replay import training
from crosscheck_replay import pool, study


class Crosscheck(unittest.TestCase):
    def test_any_single_bad_index(self):
        rows = training(pool(48))
        model = learn(rows)
        for truth, bits in rows:
            # Only a query on the clean path can first change that path.
            clean = []
            def probe(i):
                clean.append(i)
                return bits[i]
            self.assertEqual(plan(model, probe, 9, verify="distinct")["ops"], list(truth))
            for bad in clean:
                seen = set()
                def ask(i):
                    self.assertNotIn(i, seen)
                    seen.add(i)
                    return bits[i] ^ (i == bad)
                self.assertEqual(plan(model, ask, 9, verify="distinct")["ops"], list(truth))
                self.assertLessEqual(len(seen), 9)

    def test_insufficient_evidence(self):
        for size, budget in ((1, 9), (2, 9), (3, 2)):
            model = learn([[[0], [0]*size], [[1], [1]*size]])
            answer = plan(model, lambda i: int(i == 0), budget, verify="distinct")
            self.assertEqual(answer, dict(ops=[], remaining=2))

    @needs_fixture("crosscheck.json")
    def test_isolated(self):
        actual = study()
        self.assertEqual(actual, json.loads(Path(__file__).with_name("evidence").joinpath("crosscheck.json").read_text()))
        self.assertEqual(actual["clean"]["passed"], 640)
        self.assertEqual(actual["single"]["passed"], 640)
        self.assertEqual(actual["repeat"]["wrong"], 640)
        self.assertEqual(actual["correlated"]["wrong"], 640)
        self.assertEqual(actual["short"]["declined"], 384)
        self.assertEqual(actual["short"]["wrong"], 0)
