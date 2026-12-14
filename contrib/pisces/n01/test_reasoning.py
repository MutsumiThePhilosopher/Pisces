import importlib.util
import unittest

enabled = all(importlib.util.find_spec(n) for n in ("torch","numpy","safetensors"))
if enabled:
    import torch
    from torch import nn
    from .linked import arrange,explicit
    from .reasoning import Iteration,Inputs,Clock,labels,learning
    from .slate import Resolver,Spec


@unittest.skipUnless(enabled,"torch + numpy + safetensors required")
class Reasoning(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3719)
        torch.set_num_threads(1)
        self.anchors = torch.randn(12,6,16)
        self.y = torch.randint(0,8,(12,6))
        self.graph = arrange(self.anchors,self.y,5,1403)
        self.net = Iteration(16)
        self.fixed = Resolver(Spec(width=16,rank=16,hidden=16,depth=1,sketch=8)).eval().requires_grad_(False)

    def test_changing_hidden_labels_does_not_change_inputs(self):
        other = arrange(self.anchors,(self.y+1)%8,5,1403)
        self.assertTrue(torch.equal(self.graph.desired,other.desired))
        for x,y in zip(self.graph.inputs,other.inputs):
            self.assertTrue(torch.equal(x,y))
        self.assertFalse(torch.equal(self.graph.target,other.target))
        self.assertTrue(torch.equal(self.graph.inputs.observed,self.graph.depth==0))

    def test_internal_steps_leave_anchors_and_real_clocks_fixed(self):
        x = self.graph.inputs
        snap = tuple(t.clone() for t in x)
        initial = Clock(38135.,23)
        _,v = self.net(self.fixed,x,8,initial)
        _,more = self.net(self.fixed,x,32,initial)
        self.assertTrue(torch.equal(v.working,more.working))
        self.assertEqual(more.clock,Clock(38135.,23,32))
        torch.testing.assert_close(more.working[x.observed],x.anchors[x.observed])
        for a,b in zip(x,snap):
            self.assertTrue(torch.equal(a,b))
        _,naive = self.net(self.fixed,x,8,initial,restart=True)
        _,one = self.net(self.fixed,x,1,initial)
        torch.testing.assert_close(naive.working,one.working)
        self.assertFalse(torch.equal(naive.working,more.working))

    def test_one_update_only_reaches_direct_children(self):
        x = self.graph.inputs
        y = x._replace(anchors=x.anchors*2)
        _,a = self.net(self.fixed,x,1)
        _,b = self.net(self.fixed,y,1)
        deep = self.graph.depth>1
        torch.testing.assert_close(a.working[deep],b.working[deep])
        self.assertFalse(torch.equal(a.working[self.graph.depth==1],b.working[self.graph.depth==1]))
        y = x._replace(anchors=x.anchors+1)
        with self.assertRaises(ValueError):
            self.net(self.fixed,y,1)

    def test_stopping_and_operators_are_learnable(self):
        x = self.graph.inputs
        desired = self.graph.desired
        immediate,used = self.net.adaptive(self.fixed,x,desired,threshold=0.)
        self.assertEqual(int(used.sum()),0)
        torch.testing.assert_close(immediate,self.graph.selected(self.net(self.fixed,x,0)[0]))
        full,k = self.net.adaptive(self.fixed,x,desired,threshold=1.)
        self.assertEqual(int(k.sum()),8*len(desired))
        result,_ = self.net(self.fixed,x,8)
        torch.testing.assert_close(full,self.graph.selected(result))
        learning(result,self.graph.target).sum().backward()
        self.assertTrue(all(w.grad is None for w in self.fixed.parameters()))
        self.assertGreater(float(self.net.transform.grad.norm()),0.)
        self.assertGreater(float(self.net.validity[-1].weight.grad.norm()),0.)

    def test_date_arithmetic_is_confined_to_reference(self):
        class Reference(nn.Module):
            @staticmethod
            def word(x):
                return x

            @staticmethod
            def policy(x):
                return x[...,:8]

            @staticmethod
            def predict(x):
                return x[...,:7]

        z = nn.functional.one_hot(self.y,8).float()*20.-10.
        data = arrange(z,self.y,5,31199)
        result = explicit(Reference(),data.inputs)
        self.assertTrue(labels(result,data.target).all())
        with self.assertRaises(ValueError):
            explicit(Reference(),data.inputs,4)

    def test_neutral_update_cannot_turn_unbound_work_into_a_dated_answer(self):
        from .centered import Neutral
        net = Neutral(16)
        with torch.no_grad():
            net.pending.normal_()
        x = self.graph.inputs
        state = net.start(x,Clock(77.,24))
        for k in range(5):
            before_contact = self.graph.depth>k
            expected = net.pending.expand_as(state.working)
            self.assertTrue(torch.equal(state.working[before_contact],expected[before_contact]))
            state = net.step(x,state)
        self.assertTrue(torch.equal(state.working[x.observed],x.anchors[x.observed]))
        self.assertFalse(torch.equal(state.working[~x.observed],expected[~x.observed]))
