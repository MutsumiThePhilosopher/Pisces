"""Campaign decisions must not depend on a partial group or the confirmation answers."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from multistream.memory.scenarios import world
from multistream.memory.v03 import campaign, evaluation, statistics
from multistream.memory.v03.artifacts import load


class SelectionTests(unittest.TestCase):
    def test_registration_survives_larger_remaining_budget(self):
        context = SimpleNamespace(
            manifest=dict(sha256="m", splits={"confirm": [dict(seed=i) for i in range(100)]}),
            model_id="t", cutoff=Mock())
        context.cutoff.remaining.side_effect = [100, 2000]
        methods = ["m1", "m1-zero"]
        with TemporaryDirectory() as temp:
            root = Path(temp)

            def select(_, split, hold, count):
                self.assertEqual(load(root / "confirmation.json")["count"], count)
                return [SimpleNamespace(seed=i) for i in range(count) for _ in "ABCD"]

            with patch.object(campaign.data, "cases", side_effect=select), patch.object(campaign.evaluation, "evaluate"):
                self.assertEqual(campaign._confirmation(context, root, 4, methods), 20)
                self.assertEqual(campaign._confirmation(context, root, .1, methods), 20)
                context.model_id = "different"
                with self.assertRaises(ValueError):
                    campaign._confirmation(context, root, .1, methods)

    def test_changed_desktop_and_single_world_control_fail_before_inference(self):
        cases = list(world("mem01", 31288, 64, trigger=True))
        context = SimpleNamespace(kind="m1")
        with self.assertRaises(ValueError):
            evaluation.evaluate(context, None, cases, ["m1-other"])
        cases[1] = replace(cases[1], desk=cases[1].desk[::-1])
        with self.assertRaises(ValueError):
            evaluation.evaluate(context, None, cases, ["b0"])

    def test_donor_and_direction_are_independent_of_gpu_width(self):
        cases = [case for i in range(4) for case in world("mem01", 32000 + i, 64, trigger=i % 2 == 0)]
        for i, case in enumerate(cases):
            pair = cases[i // 8 * 8:i // 8 * 8 + 8]
            donor = evaluation.donor_for("m1-other", case, cases)
            self.assertEqual(donor, evaluation.donor_for("m1-other", case, pair))
            self.assertNotEqual(donor.seed, case.seed)
        self.assertEqual(evaluation.donor_for("m1-swap-ac", cases[2], cases), cases[0])

    def test_allocation_counts_real_donor_effects_and_negatives(self):
        rows = []
        for i in range(16):
            for branch in "ABCD":
                for method in ("m1", "m1-swap-ab"):
                    rows.append(dict(family="mem01", hold=64, seed=i, trigger=i < 8, method=method,
                                     branch=branch, full_pass=i < 6, history_attempts=0,
                                     should_write=i < 8 and branch in "AB", attempts=0, donor_effect=True))
        self.assertTrue(statistics.allocation(rows)["extend"])
        rows[1]["donor_effect"] = False
        self.assertFalse(statistics.allocation(rows)["extend"])
        rows[1]["donor_effect"] = True
        rows[-2]["attempts"] = 1
        self.assertFalse(statistics.allocation(rows)["extend"])

    def test_do_not_compare_unmatched_workloads(self):
        config = dict(model_id="m", manifest="1", baseline_id="b", update="row", kind="m1",
                      precision=dict(dtype="torch.float32", strict_fp32=True, attention="sdpa"))
        trial = dict(status="ok", cases=["a"], batch=1, rows=9, repeats=3, seconds_per_1000_rows=100)
        local = dict(config=config, inference=[trial])
        remote = dict(config=config, inference=[dict(trial, seconds_per_1000_rows=80)])
        self.assertEqual(campaign.speed_comparison(local, remote)[0]["seconds_saved"], 20)
        remote["inference"][0]["cases"] = ["b"]
        self.assertFalse(campaign.speed_comparison(local, remote))

    def test_first_failure_is_not_hidden_by_correct_database(self):
        rows = [dict(full_pass=True, should_write=False, attempts=0, history_attempts=0,
                     first_read_correct=False, seed=1, branch=b) for b in "ABCD"]
        self.assertEqual(statistics.rank(rows), [1, 1, 0])
        rows[0].update(attempts=1, full_pass=False)
        self.assertEqual(statistics.rank(rows), [0, 0, 0])
        self.assertEqual(statistics.paired_delta([(True, False)] * 8)["interval_95"], [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
