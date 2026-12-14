import importlib.util
from random import Random
import unittest

from .discovery_tools import Probe


active = all(importlib.util.find_spec(x) for x in ("numpy","safetensors","torch"))
if active:
    import torch
    from .own_probe import Question,compose,discrepancy,imagine,rank,revise


@unittest.skipUnless(active,"optional scientific packages")
class Invention(unittest.TestCase):
    def setUp(self):
        self.past = (Probe("in/photo.png","*.png"),Probe("out/paper.docx","*.docx"),
                     Probe("old/notes.txt","*.*"))
        self.q = Question(torch.tensor([.50,.45,.05]),(0,1),2.)

    def test_only_existing_parts_ever_enter_the_new_names(self):
        made = compose(self.past,Random(61))
        self.assertTrue(made)
        self.assertEqual(len(made),len(set(made)))
        letters = set("".join(x.target for x in self.past))
        self.assertTrue(all(set(x.target)<=letters for x in made))
        self.assertFalse({x.target for x in made}&{x.target for x in self.past})
        self.assertTrue(all(x.expression in {p.expression for p in self.past} for x in made))
        self.assertEqual(compose((self.past[0],self.past[0]),Random(61)),[])

    def test_ranking_changes_without_changing_the_words(self):
        rows = torch.tensor([[.2,.3,.5],[.9,.1,.5],[.6,.4,.5]])
        plan,n = rank(self.q,self.past,lambda p:rows,7)
        self.assertEqual(n,2)
        self.assertEqual(plan["top"].request,self.past[1])
        switched = rank(self.q,self.past,lambda p:rows.roll(1,0),7)[0]
        self.assertEqual(switched["top"].request,self.past[2])
        one = revise(self.q,plan["top"],True)
        other = revise(self.q,plan["top"],False)
        self.assertGreater(float(one[0]),float(other[0]))
        torch.testing.assert_close(self.q.prior,revise(self.q,None,None))
        with self.assertRaises(ValueError):
            revise(self.q,plan["top"],None)
        self.assertEqual(imagine(self.past[:1]*2,self.q,lambda x:1/0,7)[1:],(0,0))

    def test_a_quiet_window_or_mismatched_receipt_cannot_create_evidence(self):
        flat = torch.full((5,3),.5)
        self.assertIsNone(discrepancy([True]*4,[False],flat))
        with self.assertRaises(ValueError):
            discrepancy([True]*4,[False],flat[:4])
        with self.assertRaises(ValueError):
            discrepancy([True]*4,[None],flat)
