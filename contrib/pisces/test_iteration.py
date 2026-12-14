"""Independent consistency checks for the retained CPU comparison."""

from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

import numpy as np

from gru import GRU
from iteration_replay import ENCODER, MACS, STEPS, iterate
from sequence_replay import QUIET, UNITS, WIDTH, dataset


class IterationTests(unittest.TestCase):
    def test_round_trip(self):
        model = GRU(WIDTH, UNITS, 827)
        streams, _, _ = dataset(182, 4)
        states, _ = model.forward(ENCODER[streams[:, :-STEPS]])
        saved = states.copy()
        self.assertTrue(np.all(streams[:, -STEPS:] == QUIET))
        expected, _ = model.forward(ENCODER[streams])
        np.testing.assert_array_equal(iterate(model, states), expected)
        np.testing.assert_array_equal(iterate(model, states, "exact"), expected)
        self.assertFalse(np.array_equal(iterate(model, states, "rounded"), expected))
        np.testing.assert_array_equal(states, saved)

    def test_budget(self):
        matrices = [v for v in GRU(WIDTH, UNITS, 1).weights.values() if v.ndim == 2]
        self.assertEqual(sum(m.size for m in matrices)*STEPS + UNITS, MACS)
        self.assertEqual(204*UNITS*2+UNITS, MACS)

    @needs_fixture("iteration-budget.json")
    def test_report(self):
        data = json.loads(Path(__file__).with_name("evidence").joinpath("iteration-budget.json").read_text())
        for run in data["results"]:
            self.assertEqual(run["width"], int(min(run["calibration_us"],
                             key=lambda w: abs(run["calibration_us"][w]-run["target_us"]))))
            for rows in run["groups"].values():
                self.assertEqual(rows["exact_text"]["errors"], rows["iterate"]["errors"])
                self.assertEqual(rows["exact_text"]["mean_final_l2"], 0)
                for arm in rows.values():
                    self.assertEqual(sum(r["choices_correct"] for r in arm["score"].values()), arm["correct"])
                    self.assertEqual(data["batch"]-len(set(arm["errors"])), arm["correct"])
                    self.assertEqual(len(set(arm["errors"]) ^ set(rows["iterate"]["errors"])), arm["changed"])
                ratio = rows["near_time"]["cpu_us"]/rows["iterate"]["cpu_us"]
                self.assertEqual(abs(ratio-1) <= .2, rows["near_time"]["within_20_percent"])


if __name__ == "__main__":
    unittest.main()
