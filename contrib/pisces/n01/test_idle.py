"""No question at selection. No undisclosed outcome on a miss."""
import importlib.util
import unittest

from .idle_scene import generate


class IdleSituations(unittest.TestCase):
    def test_hidden_world_pair_has_identical_shown_evidence(self):
        visible = list(generate("dev",715,32,"aligned"))
        hidden = list(generate("dev",715,32,"invisible"))
        for x,y in zip(visible,hidden,strict=True):
            self.assertEqual(x.shown(),y.shown())
            self.assertEqual(x.allowed,y.allowed)
            self.assertNotEqual(x.scene,y.scene)
            self.assertEqual(x.future,y.future)

    def test_new_detail_replay_and_rights(self):
        for case in generate("dev",66131,12,"refused"):
            self.assertIsNone(case.detail(None))
            for i,allowed in enumerate(case.allowed):
                slot = 8-len(case.allowed)+i
                if not allowed:
                    with self.assertRaises(ValueError):
                        case.reveal(slot)
                elif case.audit(slot)=="repeat":
                    self.assertIsNone(case.detail(slot))
                else:
                    self.assertEqual(case.audit(slot),"noise")
                    self.assertIsNotNone(case.detail(slot))


enabled = all(importlib.util.find_spec(x) for x in ("torch","numpy","safetensors"))
if enabled:
    import torch
    from .encounters import pool
    from .idle_fit import equal_number,same_count
    from .idle_runtime import World
    from .initiative import Inquiry,choose,outcomes
    from .semantic import Features
    from .slate import Resolver,Spec


@unittest.skipUnless(enabled,"torch + numpy + safetensors required")
class NoPrompt(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7319)
        items = sum(pool("dev"),())
        self.data = Features(torch.randn(len(items),4,16),items,"mock")
        net = Resolver(Spec(width=16,rank=16,hidden=16,sketch=8,depth=1)).eval().requires_grad_(False)
        n = len(pool("dev")[0])
        net.memory.project.calibrate(self.data.rows[:n],self.data.rows[n:])
        self.net = Inquiry(16,4).eval()
        self.world = World(net,self.data)

    def test_choices_before_future_questions(self):
        x,v = self.world.arrive(list(generate("dev",771,12,"aligned")))
        y,w = self.world.arrive(list(generate("dev",771,12,"invisible")))
        self.assertTrue(torch.equal(x,y))
        torch.testing.assert_close(self.net(v),self.net(w))
        scores = self.net(v).estimate()
        a = choose(scores,v.permitted,0.)
        self.assertTrue(torch.equal(a,choose(self.net(w).estimate(),w.permitted,0.)))
        self.assertTrue((choose(scores,v.permitted,2.1)==-1).all())
        self.assertTrue((choose(scores,v.permitted&False,0.)==-1).all())
        self.assertEqual(int((same_count(v.permitted,5,1001)>=0).sum()),5)
        self.assertEqual(int((equal_number(scores,v.permitted,5)>=0).sum()),5)
        self.assertTrue((same_count(v.permitted,0,302)==-1).all())

    def test_equal_receipt_ids_do_not_duplicate_evidence(self):
        cases = list(generate("dev",991,12,"resolved"))
        x,v = self.world.arrive(cases)
        # Independent scorer locates a repeat, never a feature used to choose.
        ids = torch.tensor([next(i for i in range(1,8) if c.audit(i)=="repeat") for c in cases])
        changed,fresh = self.world.release(cases,x,ids)
        self.assertFalse(fresh.any())
        self.assertTrue(torch.equal(changed,x))
        outcome = self.world.test(cases,changed)
        self.assertEqual(outcome.action.shape,(12,6))

    def test_only_observed_actions_have_a_loss(self):
        data = list(generate("dev",81615,32))
        view,selected,gain,fresh = self.world.collect(data,443)
        result = self.net(view)
        result.utility.retain_grad()
        loss = outcomes(result,selected,gain,fresh)
        loss.backward()
        rows = torch.arange(len(selected))
        grad = result.utility.grad.abs().sum(-1)
        self.assertTrue((grad[rows,selected]>0).all())
        grad[rows,selected] = 0.
        self.assertEqual(float(grad.sum()),0.)
        self.assertTrue(all(p.grad is None for p in self.world.resolver.parameters()))
