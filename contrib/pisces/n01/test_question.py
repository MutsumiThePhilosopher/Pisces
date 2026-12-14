"""Forecast and act at different times, without running untrusted code."""
import importlib.util
from random import Random
import unittest

enabled = all(importlib.util.find_spec(m) for m in ("torch","numpy","safetensors"))
if enabled:
    import torch
    from . import opinion
    from .discovery_room import window
    from .question_bank import public,variants
    from .question_choice import offers,preferred
    from .question_exam import justify,scores


@unittest.skipUnless(enabled,"requires tensor extras")
class Investigation(unittest.TestCase):
    def test_only_new_variants_reach_the_forecasters(self):
        for index in range(10):
            scene = window("test",Random(index),"changed")
            visible = scene.visible
            used = {p.target for p in (*visible.past,*visible.recent,*visible.options)}
            variants1 = variants(visible,index+77143)
            self.assertEqual(variants1,variants(visible,index+77143))
            self.assertLessEqual(len(variants1),12)
            self.assertEqual(len(variants1),len(set(variants1)))
            self.assertTrue(all(p.target not in used for p in variants1))
            batch = [public((0,2),variants1)]
            messages = opinion.expand(batch)
            self.assertEqual(len(messages),len(variants1)*2)
            self.assertIn(opinion.METHODS[0],messages[0])
            self.assertNotIn(opinion.METHODS[2],messages[0])
            self.assertIn(opinion.METHODS[2],messages[1])

    def test_disagreement_and_agreement_are_separate(self):
        a = torch.tensor([[.01,.88],[.4,.77],[.8,.99]])
        b = torch.tensor([[.85,.02],[.48,.71],[.90,.9]])
        options,panels = offers(a,b,14788)
        self.assertEqual(options["first"].index,0)
        self.assertEqual(options["second"].index,0)
        self.assertEqual(options["consensus"].index,1)
        self.assertEqual(options["consensus"].predictions,(False,True))
        self.assertIsNone(preferred(b[2:]))
        options,_ = offers(a,b,14788,language={"small":b,"large":a})
        self.assertEqual(options["consensus"].index,0)
        self.assertNotIn("large",panels)
        self.assertIsNone(offers(a[:0],b[:0],14788)[0]["random"])

    def test_no_malformed_input_or_nonfinite_guess(self):
        for item in ("..","/tmp","query.py()","one/../two","a\nb"):
            with self.assertRaises(ValueError):
                opinion.request(0,item,"*")
        with self.assertRaises(ValueError):
            opinion.expand([[[0,0],[["one","two"]]]])
        with self.assertRaises(ValueError):
            preferred(torch.tensor([[.99,float("nan")]]))
        with self.assertRaises(ValueError):
            offers(torch.ones(2,2),torch.ones(1,2),1)

    def test_correct_abstention_and_failed_lookup(self):
        actual = torch.tensor([[False,False],[True,False],[False,True]])
        self.assertEqual(justify([2,0,0],[None,True,False],actual),[True,True,False])
        with self.assertRaises(ValueError):
            justify([2,0,0],[False,True,False],actual)
        with self.assertRaises(ValueError):
            justify([2,0,1],[None,True,False],actual)
        self.assertEqual(scores([]),{"n":0})
