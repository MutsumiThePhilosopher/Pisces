"""Structural tests for an untrained candidate. No services, credentials or tools."""
import importlib.util
import unittest

if importlib.util.find_spec("torch"):
    import torch
    from .network import Core, Shape, State, View


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional CPU PyTorch")
class Wiring(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8067)
        self.c = c = Shape(width=16, hidden=48, body=6, action=12, thought=24,
                           slots=4, traces=10, groups=3, classes=4, heads=2)
        self.model = Core(c).eval()
        self.a = torch.randn(2, c.action)
        self.dt = torch.tensor([1., 3.])
        self.s = self.model.initial(2)
        self.v = View(torch.randn(2, 4, c.width),
                      torch.tensor([[True, True, False, False]] * 2),
                      torch.randn(2, c.body), torch.tensor([[True, False, False] * 2] * 2),
                      torch.ones(2, 1, dtype=torch.bool))
        self.f = self.model.predict(self.s, self.a, self.dt)
        self.u = self.model.observe(self.f, self.v)
        self.x = torch.randn(2, 4, c.action)
        self.ok = torch.tensor([[True, False, True, True]] * 2)

    def same(self, left, right):
        for a, b in zip(left, right, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def different(self, left, right):
        self.assertGreater((left - right).detach().abs().max().item(), 1e-7)

    def test_original_forecast_precedes_evidence(self):
        prior = self.f.mean.detach().clone()
        alt = self.model.observe(self.f, self.v._replace(patches=-self.v.patches))
        self.same([prior], [self.f.mean])
        self.same([self.u.state.recurrent], [alt.state.recurrent])
        self.different(self.u.state.posterior, alt.state.posterior)
        self.different(self.u.error, alt.error)
        self.different(prior, self.model.predict(self.s, -self.a, self.dt).mean)
        self.different(prior, self.model.predict(self.s, self.a, self.dt + 100).mean)

    def test_coverage_distinguishes_silence_and_disconnection(self):
        s = self.u.state
        f = self.model.predict(s, self.a, self.dt)
        empty = View(self.v.patches, ~self.v.visible & False, self.v.body,
                     ~self.v.measured & False, ~self.v.covered)
        off = self.model.observe(f, empty)
        self.assertFalse(off.known.any())
        self.assertFalse(off.error.any())
        self.assertFalse(off.divergence.any())
        self.same([s.workspace, s.memory], [off.state.workspace, off.state.memory])
        self.same([off.state.posterior], [f.priors.mean(1)])
        self.different(s.recurrent, off.state.recurrent)
        absent = self.model.observe(f, empty._replace(covered=~empty.covered))
        self.assertEqual(absent.known.tolist(), [[False, False, True]] * 2)
        self.assertTrue((absent.error[:, -1] > 0).all())
        self.different(absent.state.memory, off.state.memory)

    def test_hidden_features_have_no_effect_or_gradient(self):
        v = self.v
        hidden = v._replace(patches=v.patches.masked_fill(~v.visible[:, :, None], float("nan")),
                            body=v.body.masked_fill(~v.measured, float("nan")))
        u = self.model.observe(self.f, hidden)
        self.same(self.u[1:], u[1:])
        self.same(self.u.state, u.state)
        patches = v.patches.clone().requires_grad_()
        body = v.body.clone().requires_grad_()
        upd = self.model.observe(self.f, v._replace(patches=patches, body=body))
        (upd.error.sum() + upd.state.posterior.square().sum()).backward()
        self.assertFalse(patches.grad[~v.visible].any())
        self.assertFalse(body.grad[~v.measured].any())
        self.assertTrue(body.grad[v.measured].any())
        self.assertTrue(patches.grad[v.visible].any())

    def test_internal_activity_changes_control_but_is_not_evidence(self):
        s = self.u.state
        clone = [x.detach().clone() for x in s]
        t = self.model.think(s, self.v.patches, self.v.visible)
        self.same(s, clone)
        self.same(s[:4], t[:4])
        self.different(s.thought, t.thought)
        self.different(s.intent, t.intent)
        p = self.model.propose(s, self.x, self.ok, self.dt)
        q = self.model.propose(t, self.x, self.ok, self.dt)
        self.same([p.forecast.mean], [q.forecast.mean])
        for a, b in zip(p[:2], q[:2]):
            self.different(a, b)
        self.different(p.logits[:, :-1][self.ok], q.logits[:, :-1][self.ok])
        self.different(p.logits[:, -1], q.logits[:, -1])

    def test_unavailable_recollection_is_masked(self):
        s = self.u.state
        hidden = torch.zeros_like(self.v.visible)
        a = self.model.think(s, self.v.patches, hidden)
        b = self.model.think(s, self.v.patches * 100., hidden)
        self.same(a, b)
        self.different(a.thought, self.model.think(s, self.v.patches, ~hidden).thought)

    def test_candidates_have_no_positional_preference_and_can_be_empty(self):
        m = self.model
        s = self.u.state
        p = m.propose(s, self.x, self.ok, self.dt)
        perm = torch.tensor([3, 2, 0, 1])
        q = m.propose(s, self.x[:, perm], self.ok[:, perm], self.dt)
        torch.testing.assert_close(p.logits[:, perm], q.logits[:, :-1])
        denied = m.propose(s, self.x, self.ok & False, self.dt).logits.softmax(-1)
        self.assertTrue((denied[:, -1] == 1).all())
        empty = m.propose(s, self.x[:, :0], self.ok[:, :0], self.dt)
        self.assertEqual(empty.logits.shape, (2, 1))
        self.assertIsNone(empty.forecast)
        hidden = self.x.masked_fill(~self.ok[:, :, None], float("nan"))
        self.same([p.logits], [m.propose(s, hidden, self.ok, self.dt).logits])

    def test_memory_is_on_the_path_to_later_predictions_and_proposals(self):
        state = self.u.state
        erased = state._replace(memory=torch.zeros_like(state.memory))
        p = self.model.propose(state, self.x, self.ok, self.dt)
        q = self.model.propose(erased, self.x, self.ok, self.dt)
        self.different(p.forecast.mean, q.forecast.mean)
        self.different(p.logits[:, :-1][self.ok], q.logits[:, :-1][self.ok])
        self.different(p.recall, q.recall)
        self.different(p.focus, q.focus)

    def test_marginal_moments_against_enumeration(self):
        # Exact enumeration is affordable only in this small fixture.
        c = self.c
        choices = torch.cartesian_prod(*(torch.arange(c.classes) for _ in range(c.groups)))
        latent = torch.nn.functional.one_hot(choices, c.classes).float()
        h = self.f.hidden[:1].expand(len(choices), -1)
        p = self.f.priors.mean(1)[:1]
        weights = (p * latent).sum(-1).prod(-1).unsqueeze(-1)
        mu, var, _ = self.model._decode(h, latent)
        mean = (weights * mu).sum(0)
        variance = (weights * (var + (mu - mean).square())).sum(0)
        torch.testing.assert_close(mean, self.f.mean[0])
        torch.testing.assert_close(variance, self.f.variance[0])

    def test_branches_are_reproducible_and_leave_real_state_unchanged(self):
        state = self.u.state
        clone = [x.detach().clone() for x in state]
        def rollout():
            return self.model.imagine(state, self.x.transpose(0, 1), [self.dt]*4,
                                      torch.Generator().manual_seed(7))
        a, b = rollout(), rollout()
        self.same(clone, state)
        self.same(a[0], b[0])
        self.same(a[-1], b[-1])
        self.assertFalse(isinstance(a[-1], State))
        self.assertFalse(a[-1].mean.requires_grad)
        self.assertFalse(hasattr(a[-1], "memory"))

    def test_restart_restores_the_whole_internal_state(self):
        import io
        s = self.model.think(self.u.state, self.v.patches, self.v.visible)
        data = io.BytesIO()
        torch.save((self.model.state_dict(), tuple(s)), data)
        data.seek(0)
        model = Core(self.c).eval()
        weights, state = torch.load(data, map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
        p = self.model.propose(s, self.x, self.ok, self.dt)
        q = model.propose(State(*state), self.x, self.ok, self.dt)
        self.same(p[:3], q[:3])
        self.same(p.forecast[1:], q.forecast[1:])


if __name__ == "__main__":
    unittest.main()
