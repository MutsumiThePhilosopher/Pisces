import unittest

import numpy as np

from revisit_focus import MotionQuestions, RevisitFocus


class RevisitTests(unittest.TestCase):
    def test_wait_for_next_observation_then_reconsider(self):
        p, q = (1, 0), (1, 1)
        model = MotionQuestions()
        rates = np.array([[0., 0.], [.2, 2.]])
        def step(one, two, idle):
            moved = np.array([[False, False], [one, two]], bool)
            skipped, checks = model.predict(moved, rates)
            query = model.record(moved, rates, [(1, p)] if one else [], idle)
            return skipped, checks, query
        for a, b in [(1, 1), (0, 0), (0, 1), (1, 1)]:
            self.assertIsNone(step(a, b, False)[2])
        self.assertEqual(step(0, 0, True)[2]["together_with"], list(q))
        self.assertEqual(step(1, 1, False)[:2], (set(), [[1, 0, 1, 1, "together"]]))
        self.assertEqual(step(1, 1, False)[0], {p})
        self.assertEqual(step(1, 0, False)[:2], (set(), [[1, 0, 1, 1, "separate"]]))
        self.assertEqual(step(1, 1, False)[0], set())

    def test_recheck_needs_evidence(self):
        model = MotionQuestions()
        model.trials[0, 0] = (0, 1), 0
        for _ in range(64):
            self.assertEqual(model.predict(np.zeros((1, 2), bool), np.ones((1, 2))), (set(), []))
        self.assertEqual(model.predict(np.zeros((1, 2), bool), np.ones((1, 2))),
                         (set(), [[0, 0, 0, 1, "unknown"]]))
        self.assertFalse(model.links)

    def test_replacement_recovery_and_gap(self):
        model = RevisitFocus()
        a = np.zeros((96, 115, 3), np.uint8)
        b = a.copy()
        b[-7:, -12:] = 255
        c = b.copy()
        c[-4:, -6:] = 80
        for i in range(10):
            self.assertEqual(model.observe(i*.35, a), {})
        self.assertEqual(model.observe(3.5, b)["look"], [2, 3])
        self.assertEqual(model.observe(3.85, c)["look"], [2, 3])
        self.assertNotIn("look", model.observe(4.2, a))
        self.assertEqual(model.observe(6., b), {})
        self.assertFalse(model.opened)
        self.assertEqual(model.observe(6.35, a)["look"], [2, 3])
        self.assertEqual(model.observe(6.7, a[:50]), {})
        self.assertFalse(model.opened)
