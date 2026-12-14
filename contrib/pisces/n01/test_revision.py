"""Distinguish the two ways a relative follow-up can change the best action."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import revision_news

enabled = all(importlib.util.find_spec(k) for k in ("torch","numpy","safetensors"))
if enabled:
    import torch
    from safetensors.torch import save_file
    from . import revision,revision_act,revision_capture,revision_grade,revision_fit,revision_matrix


class Contrast(unittest.TestCase):
    def test_hold_one_argument_fixed(self):
        for label,(a,b) in revision_news.pairs("test",revision_news.SEED,96):
            self.assertEqual(a.question,b.question)
            if label=="prior":
                self.assertEqual(a.text,b.text)
                self.assertNotEqual(a.previous(),b.previous())
                self.assertNotEqual(a.truth(),b.truth())
            if label=="notice":
                self.assertEqual(a.scene,b.scene)
                self.assertNotEqual(a.text,b.text)
                self.assertNotEqual(a.truth(),b.truth())
            if label=="unresolved":
                self.assertEqual(a.truth(),7)
                self.assertEqual(b.truth(),7)
            if label=="unchanged":
                self.assertNotEqual(a.scene,b.scene)
                self.assertEqual(a.previous(),b.previous())
                self.assertEqual(a.truth(),b.truth())

    def test_words_have_no_overlap(self):
        seen = set()
        for split in ("fit","dev","test"):
            current = revision_news.alphabet(split)
            self.assertFalse(seen.intersection(current))
            seen.update(current)
        self.assertEqual(revision_news.shifted(7,revision_news.LAST),7)
        self.assertEqual(revision_news.shifted(6,revision_news.NEXT),0)


@unittest.skipUnless(enabled,"requires torch, safetensors and numpy")
class Amendment(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(78127)

    def test_cannot_use_prior_as_shortcut(self):
        model = revision.Transition(revision.Shape("strict",2,32))
        data = torch.randn(4,2,32,requires_grad=True)
        with self.assertRaises(ValueError):
            model(data,torch.randn(4,64))
        model(data).square().mean().backward()
        self.assertGreater(float(data.grad.abs().sum()),0)
        with self.assertRaises(ValueError):
            revision.Transition(revision.Shape("late",2,32))(data)

    def test_shared_effects_derive_from_observations(self):
        pages = torch.tensor([[[1,0],[0,1]],[[0,1],[1,0]],[[1,0],[0,1]]],dtype=torch.bool)
        codes = revision_matrix.grouping(pages)
        self.assertEqual(int(codes[0]),int(codes[2]))
        self.assertNotEqual(int(codes[0]),int(codes[1]))
        with self.assertRaises(ValueError):
            revision_matrix.grouping(torch.ones_like(pages))
        directions = torch.randn(2,4)
        frozen = torch.randn(3,3,2,5)
        glyphs = torch.randn(3,1,8)
        prior = torch.arange(2)
        new = directions[pages.long().argmax(2)]
        model = revision_matrix.calibrate(directions,frozen,glyphs,pages,prior,new)
        self.assertEqual(model.c.effects,2)
        before = model.strict(frozen[1])
        variants = model.controls(frozen[1],frozen[2],torch.randn(3,4),glyphs*0.)
        self.assertTrue(torch.equal(before,variants["matrix"]))
        with TemporaryDirectory() as temp:
            path = Path(temp)/"effect.safetensors"
            revision_matrix.save(model,path,{"identity":"trial"})
            again = revision_matrix.restore(path,"trial")
            self.assertTrue(torch.equal(again.strict(frozen[1]),before))

    def test_separate_read_cut_has_no_previous_state(self):
        samples = revision_fit.Examples(torch.randn(2,64),torch.tensor([4,3]),torch.tensor([2,5]),
            torch.tensor([1,1]),torch.tensor([5,4]),("first","new"),torch.randn(17,2,2,8),("prior",))
        paired,side = samples.material("strict",torch.arange(2))
        blank,side2 = samples.material("strict",torch.arange(2),True)
        self.assertIsNone(side)
        self.assertIsNone(side2)
        self.assertTrue(torch.equal(blank[0],blank[1]))
        self.assertFalse(torch.equal(paired[0],paired[1]))
        self.assertTrue(torch.equal(blank,samples.material("late",torch.arange(2))[0]))

    def test_no_hidden_history_in_transfer(self):
        x = torch.randn(4,64)
        with TemporaryDirectory() as d:
            good,bad,also = [Path(d)/str(i) for i in range(3)]
            save_file({"initial":x},good)
            save_file({"initial":x},bad,metadata={"extra":"not accepted"})
            save_file({"initial":x[:,:63].contiguous()},also)
            self.assertTrue(torch.equal(revision_act.load_views(good)["initial"],x))
            for path in (bad,also):
                with self.assertRaises(ValueError):
                    revision_act.load_views(path)
        with self.assertRaises(ValueError):
            revision_capture.nearest(torch.zeros(1,64),x)

    def test_measured_read_and_repeated_delivery(self):
        keys,rows,order = revision_grade.schedule("dev")
        contents,retained = revision_grade.issue(rows,order)
        self.assertEqual(retained,32)
        self.assertEqual(len(contents["exchange"]),192)
        result,counts = revision_grade.effects([1,7,3,4],[1,7,7,1])
        self.assertEqual(result.tolist(),[True,True,False,False])
        self.assertEqual(counts,dict(opened=1,empty=1,wait=2))
        with self.assertRaises(ValueError):
            revision_grade.effects([2],[8])
