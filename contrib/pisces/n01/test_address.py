"""The fitted working-state map has a narrow job. Test its causal limits."""
import importlib.util
import unittest

enabled = all(importlib.util.find_spec(n) for n in ("torch","numpy","safetensors"))

if enabled:
    import torch
    from .address import calibrate,regression
    from .query_probe import grade,labels,ridge
    import numpy as np


@unittest.skipUnless(enabled,"torch + numpy + safetensors required")
class Address(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8125)
        x = torch.tensor(labels(24),dtype=torch.float32)
        self.values = x
        self.s = torch.cat([x,.5*(x[:,0:1]+x[:,1:2]),torch.ones(len(x),1)],1)
        self.roles = torch.eye(2)
        self.feature = torch.tensor([[1.,0.,1.],[0.,1.,1.]])
        self.layer = calibrate(self.s,self.feature,self.roles,x)

    def test_only_question_selects_different_values(self):
        s = self.s.reshape(-1,2,2)
        before = s.clone()
        for i in (0,1):
            h = self.layer(s,self.feature[i:i+1])
            self.assertTrue(torch.equal(h[:,0,0].sign(),self.values[:,i]))
            self.assertTrue(torch.equal(h[:,0,1].sign(),self.values[:,i]))
            self.assertTrue(torch.equal(h.flip(0),self.layer(s.flip(0),self.feature[i:i+1])))
        self.assertTrue(torch.equal(s,before))

    def test_question_controls_recoverable_history(self):
        s = self.s.reshape(-1,2,2)
        a,b = self.feature
        def read(q):
            return self.layer(s,q[None])[:,0,0].detach().numpy()
        scored = np.stack([read(a),read(b)],axis=1)
        self.assertEqual(grade(scored)["changed"],12)
        self.assertEqual(grade(scored[:,::-1])["changed"],0)
        self.assertEqual(grade(np.tile(read(a+b)[:,None],(1,2)))["changed"],0)
        self.assertTrue(torch.equal(self.layer(torch.zeros_like(s),a[None]),torch.zeros_like(s)))

    def test_individual_queries_and_gradients(self):
        s = self.s.reshape(-1,2,2).clone().requires_grad_(True)
        q = self.feature.repeat(12,1).requires_grad_(True)
        y = self.layer(s,q)
        self.assertTrue(torch.equal(y[:,0,0].sign(),self.values[torch.arange(len(s)),torch.arange(len(s))%2]))
        y[1].sum().backward()
        for item in (s,q):
            self.assertGreater(float(item.grad[1].abs().sum()),0.)
            self.assertEqual(float(item.grad[2:].abs().sum()),0.)

    def test_supervised_fit_is_centered_and_equivariant(self):
        x,y = self.s,self.values
        ref = ridge(x.numpy(),x.numpy())@y.numpy()
        loc,w,b = regression(x,y,.001)
        np.testing.assert_allclose(ref,(x-loc).numpy()@w.numpy()+b.numpy(),atol=1.e-4)
        with self.assertRaises(ValueError):
            regression(x*0,y,.001)
        with self.assertRaises(ValueError):
            self.layer(x.reshape(-1,2,2),self.feature)

    def test_training_queries_held_out(self):
        from .schedule import ASK
        pools = {s:{q for pair in data for q in pair} for s,data in ASK.items()}
        self.assertFalse(pools["fit"] & (pools["test"]|pools["dev"]))
        self.assertFalse(pools["test"] & pools["dev"])
