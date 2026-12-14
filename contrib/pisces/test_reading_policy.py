import importlib.util
import unittest

import numpy as np

from reading_policy import Budget, Simple, LocalRegression, fit_simple, outcome, step


def stream(n=32):
    return [dict(dt=.5, x=[float(i%2)]*45, outcomes=[
        dict(cpu_us=1000, quality=.2*(i%2)), dict(cpu_us=10000, quality=.9*(i%2))]) for i in range(n)]


class Tests(unittest.TestCase):
    def test_skip_cannot_see_an_answer(self):
        returned = []

        class Spy:
            def decide(self, x, allowed):
                self_input = (x.shape, allowed)
                returned.append(self_input)
                return 0, None

            def feedback(self, action, result):
                returned.append(result.tolist())

        row = stream()[1]
        del row["outcomes"]
        self.assertEqual(step(Spy(), Budget(), row), (0, None))
        self.assertEqual(returned, [((45,), True), [0.]*4])

    def test_read_receives_only_selected_evidence(self):
        class Sink(Simple):
            def feedback(self, action, result):
                self.value = action, result

        actor = Sink("first")
        row = stream()[1]
        row["outcomes"][0] = None
        step(actor, Budget(), row)
        self.assertEqual(actor.value[0], 2)
        np.testing.assert_array_equal(actor.value[1], outcome(row["outcomes"][1]))

    def test_burst_and_recovery(self):
        budget = Budget()
        for _ in range(3):
            budget.spend(2)
        self.assertFalse(budget.advance(2.5))
        with self.assertRaises(ValueError):
            budget.spend(1)
        self.assertTrue(budget.advance(.5))
        budget.spend(1)
        self.assertTrue(budget.advance(20.))
        self.assertEqual(budget.balance, 3.)

    def test_simple_training(self):
        model = LocalRegression([stream()])
        self.assertEqual(step(model, Budget(), stream()[0])[0], 0)
        self.assertEqual(step(model, Budget(), stream()[1])[0], 2)
        self.assertIn(fit_simple([stream()])[1], (1, 2))


@unittest.skipUnless(importlib.util.find_spec("torch"), "CPU reading experiment needs PyTorch")
class Nets(unittest.TestCase):
    def test_parameter_matching_and_feedback_order(self):
        from reading_net import Acting, FAMILIES, train
        counts = []
        for family in FAMILIES:
            model, stats = train([stream()], family, 47, epochs=2)
            counts.append(stats["parameters"])
            actor = Acting(model)
            a, _ = actor.decide(np.ones(45, np.float32), False)
            self.assertEqual(a, 0)
            with self.assertRaises(ValueError):
                actor.decide(np.ones(45, np.float32), True)
            actor.feedback(a, outcome(None))
            self.assertFalse(actor.state[1][0, 3:].any())
        self.assertLess(max(counts)/min(counts), 1.003)

    def test_belief_changes_only_after_observation(self):
        import torch
        from reading_net import Acting, train
        model, _ = train([stream()], "discrete", 74, epochs=3)
        one, two = Acting(model), Acting(model)
        x = np.zeros(45, np.float32)
        self.assertEqual(one.decide(x, True), two.decide(x, True))
        prior = one.proposal[-1][0, 0]
        values = [torch.from_numpy(outcome(row["outcomes"][1])) for row in stream(2)]
        post = [model.posterior(prior, v) for v in values]
        self.assertFalse(torch.allclose(post[0], post[1]))
        self.assertTrue(torch.allclose(post[0].sum(), torch.tensor(1.)))
        for actor, value in zip((one, two), values, strict=True):
            actor.feedback(2, value.numpy())
        self.assertNotEqual(one.decide(x, True), two.decide(x, True))
