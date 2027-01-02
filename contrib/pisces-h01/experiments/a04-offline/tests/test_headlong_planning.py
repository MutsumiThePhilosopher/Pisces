from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pisces.control import Denied
from pisces.headlong_cognition import _table, apply, plan
from pisces.headlong_cognition_replay import Frames, meeting_fixture
from pisces.runtime import open_runtime
from pisces.scenario import MONDAY, WEDNESDAY

from pisces.headlong_forecast import condition, estimate, observations
from pisces.headlong_planning import CONFIRMED, PENDING, compare, evaluate


class ShortBranchPlanningTests(unittest.TestCase):
    def test_a04_reference_costs(self):
        signal = compare(0.5, 0.9)
        self.assertAlmostEqual(signal["costs"]["verify"], 3)
        self.assertAlmostEqual(signal["costs"]["rest"], 5)
        self.assertAlmostEqual(compare(0.5, 0.5)["costs"]["verify"], 7)
        self.assertEqual(compare(0.9, 0.9)["bounded_choice"], "backup")

    def test_observable_reports_get_one_policy_each(self):
        branch = compare(0.5, 0.9)["branches"]
        self.assertEqual(branch[PENDING]["followup"], "backup")
        self.assertEqual(branch[CONFIRMED]["followup"], "rest")
        self.assertAlmostEqual(sum(report["probability"] for report in branch.values()), 1)
        self.assertEqual(set(compare(0, 1)["branches"]), {CONFIRMED})

    def test_branch_budget_applies_after_the_first_step(self):
        plan = compare(0.5, 0.9, headroom=2, verify_delta=2, backup_delta=1)
        self.assertIn("verify", plan["admissible_first_actions"])
        self.assertEqual(plan["branches"][PENDING]["admissible_terminal_actions"], ["rest"])
        self.assertEqual(plan["bounded_choice"], "rest")
        self.assertNotIn("verify", compare(0.5, 0.9, headroom=1, verify_delta=2,
                                          backup_delta=1)["admissible_first_actions"])

    def test_uncovered_sensor_or_prior_cannot_nominate_check(self):
        prior = {PENDING: 0.5, CONFIRMED: 0.5}
        self.assertEqual(evaluate(None, {"trials": 20, "correct": 18}, "short_branch", 2)["selected"], "rest")
        result = evaluate(prior, {"trials": 1, "correct": 1}, "short_branch", 2)
        self.assertFalse(result["covered"])
        self.assertEqual(result["selected"], "rest")
        with self.assertRaises(ValueError):
            compare(float("nan"), 0.9)


    def test_plan_cannot_act_on_its_old_time_regime(self):
        clock = [MONDAY]
        with TemporaryDirectory() as directory, open_runtime(Path(directory), schedule_clock=lambda: clock[0]) as runtime:
            for event in meeting_fixture(Frames()):
                runtime.accept(event)
            earlier = plan(runtime)
            self.assertEqual(earlier["baseline"], "continue")
            clock[0] = WEDNESDAY + 1
            with self.assertRaises(Denied):
                apply(runtime, earlier["plan_id"], "continue", "deterministic_rule")


    def test_legacy_receipts_keep_external_evidence_without_inventing_first_load(self):
        public = {"calendar_source": "healthy", "overdue": True, "meeting": {"status": "pending"}}
        with TemporaryDirectory() as directory, open_runtime(Path(directory)) as runtime:
            runtime.db.execute("""CREATE TABLE headlong_observation (
                effect_id TEXT PRIMARY KEY, condition TEXT NOT NULL, outcome TEXT NOT NULL,
                load_delta INTEGER NOT NULL, effect_cursor INTEGER NOT NULL
            )""")
            key = condition(public, "verify")
            runtime.db.executemany("INSERT INTO headlong_observation VALUES (?,?,?,?,?)", [
                ("prior-a", key, PENDING, 3, 0), ("prior-b", key, CONFIRMED, 2, 0),
            ])
            _table(runtime)
            found = estimate(observations(runtime, public, "verify"), action="verify")
            self.assertEqual(found["evidence"], ["prior-a", "prior-b"])
            self.assertEqual(found["outcome_probabilities"], {PENDING: 0.5, CONFIRMED: 0.5})
            self.assertEqual(found["first_load_support"], 0)
            self.assertIsNone(found["mean_first_load_delta"])
