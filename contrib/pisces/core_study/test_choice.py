import importlib.util
import unittest

if importlib.util.find_spec("torch"):
    import torch
    from .choice import factorized


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional CPU PyTorch")
class Policy(unittest.TestCase):
    def test_all_suppressed_and_empty(self):
        x = torch.tensor([[-torch.inf, -torch.inf, 2.]], requires_grad=True)
        p = factorized(x)
        torch.testing.assert_close(p, torch.tensor([[0., 0., 1.]]))
        p[0, -1].backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        torch.testing.assert_close(factorized(x[:, -1:]), torch.ones((1, 1)))

    def test_duplicate_target_has_same_probability_when_certified(self):
        old = factorized(torch.tensor([[2., 1., 0.]]))
        x = torch.tensor([[2., -torch.inf, 1., 2., 0.]])
        new = factorized(x, torch.tensor([[7, 7, 9, 7]]))
        torch.testing.assert_close(new[:, 1], torch.tensor([0.]))
        torch.testing.assert_close(old[:, 0], new[:, 0] + new[:, 3])
        torch.testing.assert_close(old[:, 1:], new[:, [2,4]])

    def test_equal_score_count_is_not_evidence(self):
        for n in (1, 2, 3, 19):
            p = factorized(torch.zeros(2, n + 1))
            torch.testing.assert_close(p[:, -1], torch.full((2,), .5))
            torch.testing.assert_close(p.sum(1), torch.ones(2))

    def test_better_option_still_matters(self):
        before = factorized(torch.tensor([[-1., 0.]]))
        after = factorized(torch.tensor([[-1., 2., 0.]]))
        self.assertGreater(before[0,-1], after[0,-1])
        self.assertGreater(after[0,1], after[0,0])

    def test_two_distinct_choices_cannot_be_merged_by_label(self):
        x = torch.tensor([[1., 1., 0.]])
        torch.testing.assert_close(factorized(x), factorized(x, torch.tensor([[1, 2]])))
        with self.assertRaises(ValueError):
            factorized(x, torch.tensor([[1]]))
