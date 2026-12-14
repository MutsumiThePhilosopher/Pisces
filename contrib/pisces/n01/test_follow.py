import importlib.util
from dataclasses import replace
import unittest

from .discovery_tools import Probe

ready = all(importlib.util.find_spec(x) for x in ("numpy","safetensors","torch"))
if ready:
    import torch
    from .discovery_actor import decide
    from .follow import Search,signals,propose,initial
    from .follow_fit import payoff
    from .follow_study import result,aggregate
    from .own_probe import Question,Trial


@unittest.skipUnless(ready,"optional scientific packages")
class Follow(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.prior = Question(torch.tensor([.5,.4,.1]),(0,1),2.)
        self.probes = (Probe("home/note.txt","*.txt"),Probe("f.docx","*.*"),
                       Probe("out/intro.md","*.md"))
        first = Trial(self.probes[0],torch.tensor([.8,.3,.5]),(True,False),.2)
        matrix = torch.tensor([[.7,.22,.5],[.45,.56,.5]])
        self.search = Search(self.prior,first,self.probes[1:],matrix,3)

    def test_only_a_real_second_outcome_can_update_current_mass(self):
        later = signals(self.search,True)
        before = later.current.clone()
        noop = later.conclude(None,None)
        noop.zero_()
        self.assertGreater(float(later.conclude(0,True)[0]),float(later.conclude(0,False)[0]))
        torch.testing.assert_close(later.current,before)
        for k,answer in [(None,True),(1,None),(-1,True),(True,False),(2,False)]:
            with self.assertRaises(ValueError):
                later.conclude(k,answer)
        with self.assertRaises(ValueError):
            signals(replace(self.search,others=(Probe(self.probes[0].target,"*.*"),self.probes[1])),False)

    def test_price_can_stop_without_changing_facts(self):
        remaining = signals(self.search,False)
        state = remaining.current.clone()
        def value(x):
            return torch.tensor([[.03,5.],[.08,.0]])
        inexpensive,estimate = propose(value,remaining,316,.05)
        high,_ = propose(value,remaining,316,.1)
        self.assertEqual(inexpensive["selective"],1)
        self.assertIsNone(high["selective"])
        self.assertAlmostEqual(estimate,.08)
        torch.testing.assert_close(remaining.current,state)
        empty = signals(replace(self.search,others=(),forecasts=self.search.forecasts[:0]),False)
        self.assertTrue(all(k is None for k in propose(None,empty,21,.05)[0].values()))
        self.assertIsNone(initial(self.probes,(True,False),(True,),
                                  lambda p:torch.full((len(p),3),.5),8))

    def test_vector_training_objective_equals_real_choice_score(self):
        rng = torch.Generator().manual_seed(63)
        mass = torch.rand(25,3,generator=rng).softmax(1)
        pairs = torch.rand(12,3,generator=rng)
        truth = torch.rand(12,generator=rng)>.4
        truth[:2] = False
        expected = payoff(mass,pairs,truth)
        prob,action = decide(mass,pairs[None].expand(len(mass),-1,-1))
        for i,row in enumerate(action):
            replies = [None if k==2 else bool(truth[j*2+k]) for j,k in enumerate(row)]
            outcome = result(prob[i],row,replies,truth.view(6,2),torch.ones((6,2),dtype=torch.bool))
            self.assertEqual(outcome["success"],float(expected[i,0]))
            self.assertAlmostEqual(outcome["brier"],-float(expected[i,1])/10,places=6)
            self.assertEqual(outcome["success"]+outcome["missed"]+outcome["failed"],6)

    def test_matched_allocations_have_the_same_cost(self):
        rows = []
        for j in range(9):
            arms = {}
            for name in ("selective","random","learned","quiet","once"):
                second = int(name in ("learned","random") or (name=="selective" and j%2==1))
                arms[name] = dict(second=second,checks=second+int(name!="quiet"),
                                  success=4+second,brier=.2,found=4)
            rows.append(dict(arms=arms,n=2,kind="steady",unique_seconds=2,verification_calls=12))
        stats = aggregate(rows,50)
        for arm in ("equal","equal_value","local_random"):
            self.assertEqual(stats["methods"][arm]["second"],4)
        self.assertAlmostEqual(stats["paired"]["once"]["net"]["mean"],.95*4/9)
