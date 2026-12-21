"""No optimizer, no blind data: engineering contract checks."""
import unittest
import numpy as np
import torch
from p01.models.context_fast import ContextFastCore
from p01.models.custom_fast import FastWeightCore
from p01.train.fast_adaptation import state_bytes,encode,query_arrays,read_all,evaluate_batch,model_digest
from p01.env.plastic_support import sample_support
torch.set_num_threads(1)

class ContextFastTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(17)
    def test_exact_budget(self):
        a,b=ContextFastCore(),FastWeightCore()
        self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()))
        self.assertEqual(sum(p.numel() for p in a.shared_key.parameters()),3616)
        self.assertEqual(state_bytes(a.initialize()),1024)
        self.assertEqual(set(a.initialize()),{"P"})
    def test_dense_keys_and_effective_weight(self):
        m=ContextFastCore()
        q=torch.randn(5,44)
        k=m._query_key(q)
        self.assertTrue(torch.allclose(torch.linalg.vector_norm(k,dim=-1),torch.ones(5)))
        self.assertTrue((k.abs()>0.00001).sum().item()>120)
        P=torch.randn(5,8,32)
        state={"P":P}
        expected=torch.bmm(m.W.unsqueeze(0)+P,k.unsqueeze(-1)).squeeze(-1)
        self.assertTrue(torch.equal(m.read_features(state,q),expected))
    def test_frozen_slow_and_direct_controls(self):
        m=ContextFastCore().eval()
        worlds=[sample_support("diagnostic",i,"association",4) for i in range(3)]
        with torch.inference_mode():
            before=model_digest(m)
            out=evaluate_batch(m,"fast",worlds,np.random.default_rng(554))
            self.assertEqual(before,model_digest(m))
            for a,b in (("query_P_off","query_P_clear"),("query_P_swap","swap_state"),("before","support_frozen")):
                self.assertTrue(np.array_equal(out["prob/"+a],out["prob/"+b]))
    def test_history_gradients_reach_both_factor_branches(self):
        m=ContextFastCore()
        worlds=[sample_support("diagnostic",i,"affine",4) for i in range(3)]
        old=encode(m,worlds,"old");old["P"].retain_grad()
        after=encode(m,worlds,"support",old);after["P"].retain_grad()
        qs=query_arrays(worlds,np.random.default_rng(99))
        pred=read_all(m,after,qs["q"])
        y=torch.from_numpy(qs["y_after"]).flatten()
        torch.nn.functional.cross_entropy(pred.flatten(0,1),y).backward()
        for p in (old["P"],after["P"],m.write.weight,m.value[0].weight,m.shared_key["context"][0].weight,m.shared_key["role"][0].weight):
            self.assertGreater(float(p.grad.norm()),0.)
    def test_identical_world_query_contract(self):
        worlds=[sample_support("diagnostic",i,"affine",4) for i in range(3)]
        a=evaluate_batch(ContextFastCore(),"fast",worlds,np.random.default_rng(77))
        b=evaluate_batch(FastWeightCore(),"fast",worlds,np.random.default_rng(77))
        for k in ("queries","y_before","y_after","y_donor","strata","query_seeds","hashes"):
            self.assertTrue(np.array_equal(a[k],b[k]))
if __name__=="__main__":unittest.main(verbosity=2)
