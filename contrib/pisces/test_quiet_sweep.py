"""Rebuild accuracy from errors and check the timing and compute controls."""
from archive_fixture import needs_fixture
from hashlib import sha256
import json
from pathlib import Path
import unittest

import numpy as np

from quiet_sweep import PLAN, split
from sequence_replay import UNITS, WIDTH, ordered_rule


class SweepTests(unittest.TestCase):
    def test_split(self):
        train, _, full, labels, families = split()
        self.assertEqual(len(full), PLAN["batch"])
        for delay in PLAN["delays"]:
            x = full[:, :12+delay]
            np.testing.assert_array_equal(np.sort(x[::2]), np.sort(x[1::2]))
            np.testing.assert_array_equal(x[::2, -1], x[1::2, -1])
            for row, family, label in zip(x, families, labels):
                self.assertEqual(ordered_rule(family, row), label)
        self.assertFalse(set(map(tuple, train[:, :-4])) & set(map(tuple, full[:, :20])))

    @needs_fixture("quiet-sweep.json")
    def test_scores(self):
        result = json.loads(Path(__file__).with_name("evidence").joinpath("quiet-sweep.json").read_text())
        self.assertEqual(result["inputs"], [sha256(a.tobytes()).hexdigest() for a in split()])
        self.assertEqual([r["seed"] for r in result["runs"]], PLAN["seeds"])
        for run in result["runs"]:
            costs = run["calibration_us"]
            for delay in PLAN["delays"]:
                row = run["tests"][str(delay)]
                scores = [row["frozen"], row["linear"]]
                for n in map(str, PLAN["steps"]):
                    arms = row[n]
                    self.assertEqual(arms["exact"]["errors"], arms["iterate"]["errors"])
                    self.assertEqual(run["dense_width"][n]*2*UNITS, int(n)*3*(WIDTH+UNITS)*UNITS)
                    nearest = min(costs, key=lambda w: abs(costs[w]-run["target_us"][n]))
                    self.assertEqual(int(nearest), run["timed_width"][n])
                    ratio = arms["near_time"]["wall_us"]/arms["iterate"]["wall_us"]
                    self.assertEqual(arms["near_time"]["matched"], abs(ratio-1) <= .2)
                    scores.extend(arms.values())
                for score in scores:
                    errors = score["errors"]
                    self.assertEqual(errors, sorted(set(errors)))
                    self.assertTrue(all(0 <= i < PLAN["batch"] for i in errors))
                    self.assertEqual(score["pairs"], PLAN["batch"]//2-len({i//2 for i in errors}))
