"""Check distinct probes, exhaustive fault positions and an independent survivor count."""

from archive_fixture import needs_fixture
from itertools import product
import json
from pathlib import Path
import unittest

from active_reader import learn, one_error_policy, plan
from active_replay import training
from crosscheck_replay import pool
from one_error_replay import study


class SingleError(unittest.TestCase):
    def test_all_catalogues(self):
        for seed in range(48, 56):
            rows = training(pool(seed))
            model = learn(rows)
            run = one_error_policy(model, 8)
            for truth, bits in rows:
                for fault in range(9):
                    path = []
                    def ask(i):
                        self.assertNotIn(i, path)
                        path.append(i)
                        return bits[i] ^ (len(path) == fault)
                    self.assertEqual(run(ask), dict(ops=list(truth), remaining=1))
                    self.assertLessEqual(len(path), 8)

    def test_survivors(self):
        model = learn([[[0], [0, 0, 0, 0]], [[1], [1, 1, 0, 0]], [[2], [1, 1, 1, 1]]])
        saw_decline = False
        for budget in range(5):
            for answers in product((0, 1), repeat=budget):
                path = []
                def ask(i):
                    path.append(i)
                    return answers[len(path)-1]
                answer = plan(model, ask, budget, verify="one-error")
                survivors = [ops for ops in model[0]
                             if sum(model[1][i][ops] != bit for i, bit in zip(path, answers)) <= 1]
                self.assertEqual(answer["remaining"], len(survivors))
                self.assertEqual(answer["ops"], list(survivors[0]) if len(survivors) == 1 else [])
                saw_decline |= bool(path) and not answer["ops"]
        self.assertTrue(saw_decline)

    @needs_fixture("one-error.json")
    def test_hidden_grading(self):
        rows = study()
        self.assertEqual(rows, json.loads(Path(__file__).with_name("evidence").joinpath("one-error.json").read_text()))
        new = rows["one-error"]
        self.assertEqual(new["clean"]["passed"], 160)
        self.assertEqual(sum(new[str(i)]["injected"] for i in range(1, 9)), 1024)
        for i in range(1, 9):
            self.assertEqual(new[str(i)]["passed"], 160)
            self.assertEqual(rows["distinct"][str(i)]["declined"], 96)
        self.assertEqual(new["correlated"]["wrong"], 160)
