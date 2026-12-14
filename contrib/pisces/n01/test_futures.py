import math
import unittest

import torch

from . import futures,world


class Possibilities(unittest.TestCase):
    def test_overlap_complement_and_coverage(self):
        p = futures.Joint(("open","read","heard"),(
            (.30,(True,True,False)),(.25,(True,False,None)),(.45,(False,False,True))))
        self.assertAlmostEqual(p.ask("open").low,.55)
        self.assertAlmostEqual(p.ask(["all","open","read"]).low,.30)
        self.assertAlmostEqual(p.ask(["any","open","read"]).low,.55)
        self.assertAlmostEqual(p.ask("read","open").low,.30/.55)
        self.assertAlmostEqual(p.ask("heard").low,.45)
        self.assertAlmostEqual(p.ask("heard").high,.70)
        self.assertEqual(p.ask("heard").status,"partial")
        self.assertEqual(p.ask(["any","heard",["not","heard"]]).low,1.)
        self.assertEqual(p.ask(["all","heard",["not","heard"]]).high,0.)
        self.assertEqual(p.ask("read",["all","heard",["not","heard"]]).status,"undefined_condition")
        self.assertEqual(p.ask("new").status,"unsupported")
        self.assertEqual(p.ask("read",budget=2).status,"exhausted")
        with self.assertRaises(ValueError):
            p.partition(["open","read",["not","open"]])
        with self.assertRaises(ValueError):
            p.partition(["heard"])
        partition = p.partition(["open",["not","open"]])
        self.assertAlmostEqual(sum(r.low for r in partition),1.)

    def test_one_shared_branch(self):
        # Positive association after marginalizing the common latent cause.
        z = math.log(9)
        logits = torch.tensor([[[z,z,-z],[-z,-z,z]]])
        p = world.Prediction(torch.tensor([[-math.log(2)]*2]),logits,None,None,torch.zeros(1,3))
        two = futures.sensory(p,[0,1])
        three = futures.sensory(p,[2,1,0])
        self.assertAlmostEqual(two.ask(["all","0","1"]).low,.41,places=6)
        self.assertAlmostEqual(three.ask(["all","1","0"]).low,.41,places=6)
        self.assertAlmostEqual(two.ask("0").low,three.ask("0").low)
        self.assertAlmostEqual(three.ask("2","1").low,.18,places=6)

    def test_timing(self):
        for args,result in [
            ((None,None,True,True),"absent_in_window"),((None,None,False,True),"uncovered"),
            ((1,None,True,True),"no_receipt"),((1,None,True,False),"missing"),
            ((1,5,True,True),"arrived"),((1,8,True,True),"late")]:
            self.assertEqual(futures.Window(5,*args).status(),result)

    def test_invalid_joint_law(self):
        with self.assertRaises(ValueError):
            futures.Joint(("a",),((.4,(False,)),))
        with self.assertRaises(ValueError):
            futures.Joint(("a","a"),((1,(False,True)),))


if __name__=="__main__":
    unittest.main()
