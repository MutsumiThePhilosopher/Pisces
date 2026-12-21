"""Tests for causal/shape contract; development/synthetic only."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from models.core import Core,load_core,replicate_state,state_resources
from p01_schema import event,query
from foundation import sample_batch,encode,query_batch,logits,Config

class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)

    def test_core_import_no_generator(self):
        r=subprocess.run([sys.executable,"-c","import models.core,sys;assert 'p01_data' not in sys.modules"],cwd=ROOT,check=False)
        self.assertEqual(r.returncode,0)

    def test_model_dimensions_and_state_budget(self):
        for k in ("gru","lstm","static","stateless","matrix"):
            m=Core(k,hidden=64,key_dim=16,value_dim=16)
            res=state_resources(m)
            expect={"gru":256,"lstm":512,"static":260,"stateless":0,"matrix":1024}[k]
            self.assertEqual(res["state_bytes"],expect)
            self.assertGreater(res["query_scratch_bytes"],0)

    def test_checkpoint_roundtrip_and_query_isolation(self):
        from p01_data import sample_history,sample_queries
        for kind in ("matrix","gru","lstm","static","stateless"):
            m=Core(kind)
            h,t=sample_history("dev",198,"F03",4)
            s=m.initialize()
            for e in h.events:s=m.observe(s,e)
            snap=m.checkpoint(s)
            q=sample_queries(h,t,200,4)
            st=m.begin_query(s,q.features[0])
            a=m.readout(st);_ = m.readout(m.begin_query(s,q.features[1]))
            for k,v in m.checkpoint(s).items():np.testing.assert_array_equal(v,snap[k])
            restored=m.restore(snap)
            np.testing.assert_array_equal(a,m.readout(restored,q.features[0]))
            self.assertEqual(a.shape,(9,))

    def test_direct_read_and_no_capture(self):
        m=Core("matrix")
        x=torch.tensor(event("SET",entity=3,value=1))
        q=torch.tensor(query("VALUE",entity=3))
        before=m.initialize()
        after=m.observe(before,x)
        self.assertGreater(float(after["M"].norm()),0)
        self.assertEqual(float(m.read_features(after,q,disable_read=True).norm()),0)
        self.assertIs(m.observe(after,x,disable_write=True),after)

    def test_end_to_end_multiquery_gradient(self):
        for kind in ("gru","lstm","static","matrix","stateless"):
            m=Core(kind)
            row,x,mask=sample_batch("train",list(range(8)),Config("F02",4))
            x.requires_grad_()
            s=encode(m,x,mask)
            q,y,_=query_batch(row,list(range(40,48)),4)
            lg=logits(m,s,q)
            loss=F.cross_entropy(lg.reshape(-1,9),y.reshape(-1))
            loss.backward()
            if kind=="stateless":self.assertIsNone(x.grad)
            else:
                self.assertIsNotNone(x.grad)
                self.assertGreater(float(x.grad[:,0].norm()),0.)
            if kind=="matrix":
                for n in ("K.weight","V.weight","Q.weight","entity_key.weight","write_gate.weight","forget_gate.weight"):
                    g=dict(m.named_parameters())[n].grad
                    self.assertIsNotNone(g,n);self.assertTrue(torch.isfinite(g).all());self.assertGreater(float(g.norm()),0.,n)

    def test_mask_padding_no_writes(self):
        m=Core("matrix")
        a=torch.tensor(event("SET",entity=1,value=0))
        b=torch.tensor(event("SET",entity=0,value=3))
        x=torch.stack([a,b]).unsqueeze(0)
        s=encode(m,x,torch.tensor([[True,False]]))
        torch.testing.assert_close(s["M"],m.observe(m.initialize(),a)["M"],rtol=0,atol=0)

    def test_safe_numeric_weight_roundtrip(self):
        m=Core("matrix").eval()
        s=m.observe(m.initialize(),event("REVISE",entity=1,value=2))
        q=query("VALUE",entity=1)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"model.npz";m.save(p);r=load_core(p)
            np.testing.assert_array_equal(m.readout(s,q),r.readout(r.restore(m.checkpoint(s)),q))
            bad=m.checkpoint(s);bad["M"][0,0,0]=np.nan
            with self.assertRaises(ValueError):r.restore(bad)

if __name__=="__main__":
    torch.set_num_threads(1);unittest.main()
