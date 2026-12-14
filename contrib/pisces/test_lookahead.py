"""Test action values separately from beliefs and future simulator outcomes."""
from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import time
import unittest

from drift_replay import replay
from ledger import Ledger
from lookahead_replay import study
from prediction import FOUND, MISSING, lookahead, mixture
from prediction_replay import event, seed
from test_replay import instance


class LookaheadTests(unittest.TestCase):
    def test_branch_values(self):
        past = [(None, None)]*2+[(str(i), MISSING) for i in range(3)]
        prior = mixture(past)
        result = lookahead(past)
        for key in ("p_found", "feedback", "regimes", "skipped", "external", "internal_units"):
            self.assertEqual(prior[key], result[key])
        for name, value in (("found", FOUND), ("missing", MISSING), ("skip", None)):
            branch = result["branches"][name]
            h = [("first", value)] + past
            p = mixture(h)["p_found"]
            self.assertEqual(branch["next_p"], p)
            def terminal(obs):
                return min(2, 5*mixture([("second", obs)]+h)["p_found"])
            optimum = min(2+p*terminal(FOUND)+(1-p)*terminal(MISSING), 5*p+terminal(None))
            self.assertAlmostEqual(optimum, branch["future_cost"])
        self.assertLess(5*prior["p_found"], 2)
        self.assertLess(result["expected_costs"]["check"], result["expected_costs"]["rest"])

    @needs_fixture("lookahead.json")
    def test_return_sweep(self):
        results = study()
        stored = Path(__file__).with_name("evidence")/"lookahead.json"
        self.assertEqual(results, json.loads(stored.read_bytes()))
        absent = results["absent"]
        self.assertGreater(len(absent["lookahead"]["checks"]), len(absent["mixture"]["checks"]))
        for n in range(8, 25):
            for mode in ("mixture", "lookahead"):
                row = results[f"return_{n}"][mode]
                probe = next(i for i in absent[mode]["checks"] if i>n)
                self.assertEqual([i for i in row["checks"] if i<=probe],
                                 [i for i in absent[mode]["checks"] if i<=probe])
                self.assertEqual(row["cost"], 2*len(row["checks"])+5*len(row["missed"]))

    def test_feedback(self):
        absent = replay([False]*20, "lookahead")
        returned = replay([False]*12+[True]*8, "lookahead")
        for a,b in zip(absent[:13], returned[:13]):
            self.assertEqual((a["p"], a["check"]), (b["p"], b["check"]))
        self.assertTrue(returned[12]["check"])
        self.assertGreater(returned[13]["p"], absent[13]["p"])

    def test_native(self):
        probabilities = []
        for mode, action in (("mixture", "rest"), ("lookahead", "check")):
            with instance("lookahead-"+mode) as run:
                run.state.mkdir(mode=0o700, exist_ok=True)
                db = Ledger(run.state/"control.sqlite3")
                now = int(time.time())
                with closing(db.db):
                    seed(db, [False]*3, label="local", now=now)
                    for i in (5,6):
                        db.ingest(event("expectation", f"visit-{i}", dict(label="new",due=now),
                                        version=i, at=now))
                run.start(predictor=mode, policy="value", attention="competition")
                candidate = run.candidate(trigger="startup", expectation="visit-6", action=action)
                self.assertEqual(candidate["workspace"]["consumed"]["action"], action)
                self.assertEqual(run.receipt(candidate)["status"], "applied")
                forecast = candidate["alternatives"]["check"]
                self.assertEqual(forecast["skipped"], 2)
                self.assertEqual(len(forecast["feedback"]), 3)
                probabilities.append(forecast["p_found"])
        self.assertEqual(*probabilities)
