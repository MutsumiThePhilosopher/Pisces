from collections import Counter
import importlib.util
from random import Random
import unittest

from .file_order import KINDS,sample,twins,trial,pairs

enabled = all(importlib.util.find_spec(k) for k in ("torch","numpy","safetensors"))
if enabled:
    import torch
    from .file_order_data import glyphs,texts,cases
    from .order_cell import Controller,Size


class MatchedFiles(unittest.TestCase):
    def test_same_symbols_different_physics_and_late_preference(self):
        rng = Random(811)
        for split in ("fit","dev"):
            for _ in range(4):
                reference = sample(rng,split)
                for kind in KINDS:
                    one,two = twins(reference,kind)
                    x,y,_ = trial(one)
                    a,b,_ = trial(two)
                    self.assertEqual(tuple(map(Counter,x)),tuple(map(Counter,a)))
                    self.assertEqual(sum(i!=j for i,j in zip(x,a)),1)
                    self.assertEqual(y.language!=b.language,kind in KINDS[:3])
                    self.assertEqual(y.paths!=b.paths,kind in KINDS[:3])
                    if kind=="preference":
                        self.assertNotEqual(y.action,b.action)
                        self.assertEqual(x[:2],a[:2])
                    if kind=="cancelled":
                        self.assertEqual(y,b)
                    if kind=="ownership":
                        self.assertNotEqual(one.item,one.neighbor)
                        self.assertEqual(x[0],a[0])
                        self.assertEqual(x[2],a[2])
                        self.assertEqual(trial(one,y.action)[2],True)

    def test_unknown_test_recipe(self):
        with self.assertRaises(ValueError):
            list(pairs("test",1125,12))
        if enabled:
            with self.assertRaises(ValueError):
                cases("test")


@unittest.skipUnless(enabled,"torch + numpy + safetensors required")
class Streaming(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(6321)
        torch.set_num_threads(1)
        groups = list(pairs("dev",931,10))
        visible = [case.visible() for _,both in groups for case in both]
        self.data = tuple(glyphs(x) for x in zip(*visible))

    def test_symbol_baseline_cannot_tell_order(self):
        net = Controller(Size(model="bag"))
        result = net(*self.data)
        for field in result:
            torch.testing.assert_close(field[::2],field[1::2],rtol=0,atol=0)

    def test_cold_receipt_only_and_no_question_leak(self):
        net = Controller(Size())
        first,later,ask = self.data
        old = net.first(first)
        self.assertEqual(old.size(1),net.carried)
        now = net.second(old,later)
        base = net.last(now,ask)
        masked = net.last(now,ask,read=False)
        self.assertTrue(torch.equal(base.word,masked.word))
        self.assertTrue(torch.equal(base.forecast,masked.forecast))
        self.assertFalse(torch.equal(base.action,masked.action))
        gradient, = torch.autograd.grad(base.word.sum(),(old,))
        self.assertTrue(gradient[:,net.c.hidden:].abs().sum()>0)
        with self.assertRaises(ValueError):
            net.second(now,later)

    def test_no_relative_batch_position_or_padding_channel(self):
        model = Controller(Size()).eval()
        extra = tuple(torch.nn.functional.pad(t,(0,8)) for t in self.data)
        result = model(*self.data)
        pads = model(*(x.flip(0) for x in extra))
        for a,b in zip(result,pads):
            torch.testing.assert_close(a,b.flip(0),atol=1.e-5,rtol=1.e-5)
        for x in self.data:
            self.assertTrue(torch.equal(glyphs(texts(x)),x))
        with self.assertRaises(ValueError):
            texts(torch.tensor([[7,0,6]]))
