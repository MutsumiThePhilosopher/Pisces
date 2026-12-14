import unittest

import torch

from .discovery import Belief,Experience
from .inquiry import Filter,adopt,estimate,old_state,scores,select,use


class InquiryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7821)
        self.f = Filter()
        self.p = .01+.98*torch.rand(3,16,7)
        self.y = torch.rand(3,16)>.5
        self.q = .01+.98*torch.rand(3,12,7)
        self.r = torch.rand(3,12)>.5
        self.practice = .01+.98*torch.rand(256,7)

    def test_no_order_label_or_future(self):
        order = torch.randperm(7)
        baseline = self.f.read(self.p,self.y)
        changed = self.f.read(self.p[:,:,order],self.y)
        torch.testing.assert_close(changed,baseline[:,:,order])
        later = self.p.clone()
        later[:,12:] = .6
        torch.testing.assert_close(self.f.read(later,self.y)[:,:12],baseline[:,:12])
        signalless = self.f.read(self.p,self.y,reopen=False)
        torch.testing.assert_close(signalless[:,:14],baseline[:,:14])

    def test_real_receipt_updates_one_branch(self):
        state = self.f.read(self.p,self.y)[:1,-1].clone()
        prior = state.clone()
        current = self.f.mass(state)[0]
        choices = estimate(current,self.q[0],self.practice,self.f,state)
        torch.testing.assert_close(state,prior)
        for found,possible in [(True,choices.yes),(False,choices.no)]:
            arrived = adopt(self.f,state,self.q[0,5],found)
            torch.testing.assert_close(arrived,possible[5])
        with self.assertRaises(ValueError):
            adopt(self.f,state,self.q[0,5],None)

    def test_match_old_learner(self):
        belief = Belief(7,.18)
        for j,(p,r) in enumerate(zip(self.p[0],self.y[0],strict=True)):
            if j==14:
                belief.uncertain()
            belief.observe(Experience(j+1,p,bool(r)))
        torch.testing.assert_close(old_state(self.p[0],self.y[0]),belief.mass)
        candidates = estimate(belief.mass,self.q[0],self.practice)
        self.assertGreater(float(candidates.value.min()),-1.e-5)
        self.assertIsNone(select(estimate(belief.mass,self.q[0,:0],self.practice)))

    def test_responses_and_no_future_bypass(self):
        weights = torch.full((1,1,7),1./7)
        later = torch.tensor([.8,.1,.2,.1,.1,.9]).repeat(2)[:,None].expand(12,7)
        expected = torch.tensor([.8,.1,.18])
        torch.testing.assert_close(scores(weights,later[None])[0,0,0],expected)
        self.assertEqual(use(weights[0,0],later)[1],[0,2,1]*2)
        self.assertEqual(use(weights[0,0],later,True)[1],[0,2,1]*2)
        self.assertIsNone(select(estimate(weights[0,0],torch.full((3,7),.5),self.practice)))

    def test_gradient_and_padding(self):
        mask = torch.ones_like(self.r)
        mask[:,4:] = False
        visible = self.p.requires_grad_(True)
        loss = self.f.loss(visible,self.y,self.q,mask,self.r,self.q,self.r)
        loss.backward()
        self.assertGreater(float(self.p.grad[:,0].abs().sum()),0.)
        self.assertTrue(all(v.grad is not None and v.grad.isfinite().all() for v in self.f.parameters()))
        other = self.q.clone()
        other[~mask] = .9
        value = self.f.loss(visible,self.y,other,mask,self.r^~mask,self.q,self.r)
        torch.testing.assert_close(value,loss)


if __name__=="__main__":
    unittest.main()
