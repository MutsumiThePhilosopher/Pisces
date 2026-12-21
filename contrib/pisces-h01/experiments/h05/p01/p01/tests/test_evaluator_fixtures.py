"""End-to-end protocol wiring on engineering fixtures only; no real neural claim."""
import unittest
import torch
from p01.tests.test_intervention_fixtures import FakeCMMCore,FakePlasticCore
from p01.env.evaluate_mechanisms import (
    cmm_loss,support_loss,evaluate_cmm_world,evaluate_support_world,
)
from p01.env.plastic_support import sample_support
from p01_data import sample_history

class QueryAPI:
    def begin_query(self,state,q):
        x=self.query_proj(q)
        y,s=self.step(x,tuple(t.clone() for t in state))
        return (s,x,y)
    def think(self,st,k):
        s,x,y=st
        for _ in range(k):y,s=self.step(x,s)
        return s,x,y
    def readout_tensor(self,st):return st[-1]

class CMMFixture(QueryAPI,FakeCMMCore):pass
class PlasticFixture(QueryAPI,FakePlasticCore):pass

class TestEvaluatorFixtures(unittest.TestCase):
    def test_cmm_multiquery_gradient_and_all_conditions(self):
        core=CMMFixture()
        h,t=sample_history("diagnostic",732,"F04",entities=4,distractors=8)
        loss=cmm_loss(core,h,t,821,n=4,ticks=1)
        self.assertTrue(torch.isfinite(loss));loss.backward()  # no optimizer
        self.assertTrue(any(p.grad is not None for p in core.parameters()))
        report=evaluate_cmm_world(core,h,t,821,n=4,ticks=1)
        self.assertEqual(len(report["rows"]),4*8)
        self.assertEqual(len(report["audits"]),2+4*8)
        self.assertTrue(all(a["audit"]["calls"]==2 for a in report["audits"] if "audit" in a))
    def test_plastic_support_gradient_and_all_conditions(self):
        core=PlasticFixture()
        w=sample_support("diagnostic",731,"affine",8)
        loss=support_loss(core,w,821,ticks=1)
        self.assertTrue(torch.isfinite(loss));loss.backward() # no optimizer
        self.assertTrue(any(p.grad is not None for p in core.parameters()))
        report=evaluate_support_world(core,w,821,ticks=1,family="plastic")
        self.assertEqual(len(report["rows"]),8*13)
        self.assertEqual(len(report["audits"]),4+8*10)
        self.assertTrue(any(r["stratum"]=="new_unseen" for r in report["rows"]))
        self.assertTrue(any(r["condition"]=="query_swap_P" for r in report["rows"]))
        self.assertTrue(all(r["audit"]["calls"]==2 for r in report["audits"] if "audit" in r))

if __name__=="__main__":unittest.main(verbosity=2)
