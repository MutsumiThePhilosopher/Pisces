from dataclasses import replace
from itertools import product
from random import Random
import unittest

from .file_scene import Cabinet,INTERVENTIONS,experiment,pair,sample


class LocalFiles(unittest.TestCase):
    def test_real_open_receipts_across_actions_and_two_preferences(self):
        template = sample("fit",Random(89))
        for side,move,terminal,prefer in product(range(2),range(2),range(4),range(2)):
            args = replace(template,side=side,operation=move,terminal=terminal,preference=prefer)
            with Cabinet(args) as system:
                root = system.root
                self.assertTrue(system.expose())
                with self.assertRaises(ValueError):
                    system.execute(0)
                self.assertTrue(system.finish())
                with self.assertRaises(ValueError):
                    system.finish()
                fact = system.inspect()
                old,new = fact.paths[side],fact.paths[1-side]
                self.assertEqual(old,terminal!=3 and (terminal!=0 or not move))
                self.assertEqual(new,terminal==0)
                if old and new:
                    self.assertEqual(fact.action,prefer)
                self.assertEqual(system.execute(fact.action),True if old or new else None)
                with self.assertRaises(ValueError):
                    system.execute(fact.action)
            self.assertFalse(root.exists())

    def test_only_one_cue_changes_and_late_questions_are_identical(self):
        for split in ("fit","dev","test"):
            rng = Random(91)
            for kind in INTERVENTIONS:
                for _ in range(6):
                    a,b = pair(split,rng,kind)
                    x,y,_ = experiment(a)
                    u,v,_ = experiment(b)
                    self.assertEqual(x[2],u[2])
                    self.assertEqual(sum(s!=t for s,t in zip(x,u)),1)
                    self.assertEqual(y.paths!=v.paths,kind!="irrelevant")
                    if kind=="irrelevant":
                        self.assertEqual(y,v)

    def test_suspended_destination_preserves_the_only_original(self):
        template = replace(sample("dev",Random(11)),operation=1,terminal=2)
        first,verified,result = experiment(template,1-template.side)
        self.assertFalse(result)
        self.assertEqual(verified.action,template.side)
        self.assertEqual(first[2],template.prompt())
