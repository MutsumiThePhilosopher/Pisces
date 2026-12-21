"""Custom fast-weight architecture/mechanism engineering tests, no optimizer."""
from __future__ import annotations
import unittest
import numpy as np
import torch
from p01.models.custom_fast import FastWeightCore
from p01.train.fast_adaptation import (
    make_model,state_bytes,encode,query_arrays,read_all,evaluate_batch,model_digest
)
from p01.env.plastic_support import sample_support

torch.set_num_threads(1)
class TestCustomFast(unittest.TestCase):
    def setUp(self):torch.manual_seed(17)
    def test_equal_state_bytes_nonplastic(self):
        fast=make_model("fast");gru=make_model("gru_bytes")
        self.assertEqual(state_bytes(fast.initialize()),1024)
        self.assertEqual(state_bytes(fast.initialize()),state_bytes(gru.initialize()))
    def test_direct_effective_weight_consumed_and_no_hidden_state(self):
        m=FastWeightCore();s=m.initialize(batch=1)
        q=torch.randn(1,44);P=torch.randn_like(s["P"])
        k=m._query_key(q)
        expected=torch.bmm(m.W.unsqueeze(0)+P,k.unsqueeze(-1)).squeeze(-1)
        self.assertTrue(torch.equal(m.read_features({"P":P},q),expected))
        no=m.read_features({"P":P},q,disable_fast=True)
        clear=m.read_features({"P":torch.zeros_like(P)},q)
        self.assertTrue(torch.equal(clear,no))
        self.assertEqual(set(s),{"P"})
    def test_history_supervision_reaches_real_write(self):
        m=make_model("fast")
        worlds=[sample_support("diagnostic",i,"affine",4) for i in range(3)]
        old=encode(m,worlds,"old");new=encode(m,worlds,"support",old)
        new["P"].retain_grad()
        qs=query_arrays(worlds,np.random.default_rng(99))
        y=read_all(m,new,qs["q"])
        torch.nn.functional.cross_entropy(y.flatten(0,1),torch.from_numpy(qs["y_after"]).flatten()).backward()
        self.assertGreater(float(new["P"].grad.norm()),0.)
        for layer in (m.write,m.value[0],m.shared_key[0],m.W):
            param=layer if isinstance(layer,torch.Tensor) else layer.weight
            self.assertGreater(float(param.grad.norm()),0.)
    def test_freeze_support_direct_and_restore(self):
        m=make_model("fast").eval()
        worlds=[sample_support("diagnostic",i,"association",4) for i in range(3)]
        with torch.inference_mode():
            old=encode(m,worlds,"old");new=encode(m,worlds,"support",old)
            frozen=encode(m,worlds,"support",old,disable_write=True)
            self.assertTrue(torch.equal(old["P"],frozen["P"]))
            self.assertFalse(torch.equal(old["P"],new["P"]))
            restored=m.restore(m.checkpoint(new))
            self.assertTrue(torch.equal(restored["P"],new["P"]))
            before=model_digest(m)
            out=evaluate_batch(m,"fast",worlds,np.random.default_rng(77))
            self.assertEqual(before,model_digest(m))
            self.assertTrue(np.array_equal(out["pred/query_P_off"],out["pred/query_P_clear"]))
            self.assertTrue(np.array_equal(out["pred/query_P_swap"],out["pred/swap_state"]))
            self.assertTrue(np.array_equal(out["pred/before"],out["pred/support_frozen"]))
    def test_baseline_uses_identical_visible_queries(self):
        worlds=[sample_support("diagnostic",i,"association",3) for i in range(2)]
        with torch.inference_mode():
            a=evaluate_batch(make_model("fast").eval(),"fast",worlds,np.random.default_rng(77))
            b=evaluate_batch(make_model("gru_bytes").eval(),"gru_bytes",worlds,np.random.default_rng(77))
        for k in ("queries","y_before","y_after","y_donor","strata","query_seeds","hashes"):
            self.assertTrue(np.array_equal(a[k],b[k]),k)

if __name__=="__main__":unittest.main(verbosity=2)
