"""Operator and causal ordering tests, no behavioral teaching data."""
import unittest

import torch
from torch import nn

from .state_link import Layout,Link,coupled


class Interface(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        torch.set_num_threads(1)
        self.m = Link(Layout(16,4,5,3,width=12,heads=3,rank=4))
        self.input = [torch.randn(8,n,d) for n,d in ((7,4),(3,5))]
        self.input += [torch.randn(8,3),torch.randn(8,5,16)]

    def test_prefix_and_withdrawal(self):
        with torch.no_grad():
            before = self.m.project(*self.input)
            history = self.m.project(*(x[:5] for x in self.input))
            revised = self.m.project(*self.input,keep=torch.arange(8)!=3)
            exact = self.m.project(*(x[torch.arange(8)!=3] for x in self.input))
        for full,prior in zip(before,history):
            torch.testing.assert_close(full[:5],prior)
        torch.testing.assert_close(revised.recurrent[torch.arange(8)!=3],exact.recurrent)
        self.assertFalse(revised.memory[3].any())
        self.assertTrue(torch.equal(before.sensory,revised.sensory))
        self.assertFalse(torch.equal(before.forecast[-1],revised.forecast[-1]))
        indices = torch.tensor([0,3])
        torch.testing.assert_close(before.bank(indices),history.bank(indices))

    def test_forward_backward_and_hook_lifetime(self):
        s = self.m.project(*self.input)
        # Minimal frozen stack to assert insertion and removal, independent
        # of a particular local copy of the multi-gigabyte backbone.
        language = nn.Module()
        language.layers = nn.ModuleList([nn.Module()])
        layer = nn.LayerNorm(16).requires_grad_(False)
        language.layers[-1].post_attention_layernorm = layer
        x = torch.randn(2,3,16)
        original = layer(x)
        memory = s.bank(torch.tensor([2,6]))
        expected = layer(self.m.read(x,memory))
        with self.assertRaises(InterruptedError):
            with coupled(language,self.m,memory):
                actual = layer(x)
                raise InterruptedError
        torch.testing.assert_close(expected,actual)
        torch.testing.assert_close(layer(x),original)
        self.assertFalse(torch.equal(actual,original))
        (actual[...,0].sum()+s.forecast.sum()).backward()
        for k,v in self.m.named_parameters():
            self.assertIsNotNone(v.grad,k)
            self.assertTrue(torch.isfinite(v.grad).all(),k)
            self.assertGreater(float(v.grad.norm()),0.,k)
        self.assertTrue(all(p.grad is None for p in language.parameters()))

    def test_working_theory_is_not_a_receipt(self):
        s = self.m.project(*self.input)
        row = torch.tensor([6])
        before = s.bank(row)
        temp = self.m.theory(s,row,self.input[-1][:2])
        self.assertGreater(temp.shape[1],before.shape[1])
        torch.testing.assert_close(s.bank(row),before)
        torch.testing.assert_close(self.m.theory(s,row,None),before)

    def test_conditional_read_uses_real_write_path(self):
        from .consolidate import before_commit
        from .grounded_link import Conditional,TemporalLayout
        m = Conditional(TemporalLayout(**vars(self.m.c),physical_size=5))
        temporal = torch.randn(8,13)
        state = m.project(*self.input,change=temporal)
        q = torch.randn(2,3,16)
        rows = torch.tensor([2,6])
        prior = before_commit(m,state)
        torch.testing.assert_close(prior.recurrent[1:],state.recurrent[:-1])
        torch.testing.assert_close(prior.sensory,state.sensory)
        old = m.read(q,prior.bank(rows))
        new = m.read(q,state.bank(rows))
        self.assertFalse(torch.equal(old,new))
        blank = m.project(*self.input,change=temporal,keep=torch.zeros(8,dtype=torch.bool))
        torch.testing.assert_close(q,m.read(q,blank.bank(rows)))
        (new[...,0].sum()+state.forecast.sum()).backward()
        for k,p in m.named_parameters():
            self.assertIsNotNone(p.grad,k)
            self.assertTrue(p.grad.isfinite().all(),k)
            self.assertGreater(float(p.grad.norm()),0.,k)
