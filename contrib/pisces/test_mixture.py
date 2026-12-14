"""PS-21 feedback interventions with hidden and revealed outcomes."""
from contextlib import closing
import time
import unittest

from drift_replay import replay
from ledger import Ledger
from prediction import FOUND, MISSING, mixture
from prediction_replay import seed
from test_replay import instance


class MixtureTests(unittest.TestCase):
    def test_skips_propagate_without_evidence(self):
        history = [(str(i), FOUND if i % 2 else MISSING) for i in range(16)]
        before = mixture(history)
        after = mixture([(None, None)] + history)
        self.assertGreater(before["p_found"], .8)
        self.assertLess(after["p_found"], .2)
        self.assertEqual(after["feedback"], before["feedback"])
        self.assertEqual([m["weight"] for m in before["regimes"]], [m["weight"] for m in after["regimes"]])
        self.assertGreater(before["regimes"][-1]["weight"], .95)
        self.assertAlmostEqual(sum(m["weight"] for m in before["regimes"]), 1)
        self.assertEqual(mixture(history*4), mixture(history*5))

    def test_censored_return_failure(self):
        absent = replay([False]*48, "mixture")
        returned = replay([False]*12+[True]*36, "mixture")
        probe = next(i for i in range(12, 48) if returned[i]["check"])
        self.assertEqual(probe, 20)
        for i in range(probe+1):
            self.assertEqual(returned[i]["p"], absent[i]["p"])
            self.assertEqual(returned[i]["check"], absent[i]["check"])
        self.assertGreater(returned[probe+1]["p"], absent[probe+1]["p"])

    def test_same_counts_different_order(self):
        for label, history, action in (("alternating", [True, False]*8, "check"),
                                       ("blocks", [True]*8+[False]*8, "rest")):
            with self.subTest(label=label), instance("mixture-"+label) as run:
                run.state.mkdir(mode=0o700, exist_ok=True)
                ledger = Ledger(run.state / "control.sqlite3")
                with closing(ledger.db):
                    seed(ledger, history, label="fixture", now=int(time.time()))
                run.start(predictor="mixture", policy="value", attention="competition")
                candidate = run.candidate(expectation="heldout", trigger="startup", action=action)
                self.assertEqual(candidate["workspace"]["consumed"]["action"], action)
                forecast = candidate["alternatives"]["check"]
                self.assertEqual(len(forecast["feedback"]), 16)
                self.assertEqual(forecast["source"], "switch_mixture_v1")
                self.assertEqual(run.receipt(candidate)["status"], "applied")
