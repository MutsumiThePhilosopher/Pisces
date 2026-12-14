"""Bounded representations, separate recall, and independent fragment practice."""
import importlib.util
import unittest


ready = all(importlib.util.find_spec(x) for x in ("numpy","torch","safetensors"))
if ready:
    import base64
    from random import Random
    import numpy as np
    import torch
    from chapter_memory import BYTES, Memory, WIDTH, unpack
    from .hearing import FEATURES,phrases
    from .hearing_answer import choose
    from .hearing_cell import Binding,objective
    from .hearing_corpus import fragments
    from .hearing_worker import Online
    from .hearing_score import intervene


@unittest.skipUnless(ready,"hearing research packages")
class Recall(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(485)
        self.cell = Binding()

    def test_training_cues_do_not_overlap(self):
        text = [str(i) for i in range(24)]
        for i in range(200):
            original,a,b = fragments(text,Random(i))
            self.assertFalse(set(a.split())&set(b.split()))
            self.assertIn(a,original)
            self.assertIn(b,original)

    def test_only_shared_projection_changes(self):
        x = torch.randn(24,3,FEATURES)
        self.cell.calibrate(x)
        loss = objective(self.cell,x,torch.arange(24)//8)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(self.cell.adapter[-1].weight.grad.norm()),0.)
        self.assertIsNone(self.cell.rotation.grad)
        self.assertIsNone(self.cell.center.grad)
        with self.assertRaises(ValueError):
            objective(self.cell,x,torch.zeros(23))

    def test_bounded_speech_matches_a_single_wire(self):
        class Encoder:
            def encode(self,lines):
                out = torch.zeros(len(lines),FEATURES)
                for j,line in enumerate(lines):
                    out[j,len(line)%WIDTH] = 1.
                return out
        bank = Online(Encoder(),self.cell.eval().requires_grad_(False))
        text = ["stone"]*1234
        for i in range(0,len(text),19):
            bank.update(" ".join(text[i:i+19]))
            self.assertLess(len(bank.pending),24)
        states = bank.finish()
        self.assertEqual(bank.count,len(list(phrases(" ".join(text)))))
        self.assertFalse(bank.pending)
        for raw in states.values():
            wire = base64.b64decode(raw,validate=True)
            self.assertEqual(len(wire),BYTES)
            self.assertEqual(len(unpack(wire)),80)

    def test_time_inversion_and_empty_state(self):
        store = Memory()
        a = np.ones(WIDTH)
        b = -a
        store.add(a)
        store.add(b)
        out = store.export()
        packed = base64.b64encode(out).decode()
        source = {"bound":packed}
        questions = [(True,base64.b64encode((np.array([a,a,b])/WIDTH**.5).astype("<f4").tobytes()).decode())]
        self.assertIsNone(choose(bytes(BYTES),questions)[0]["result"])
        self.assertEqual(choose(out,questions)[0]["result"]["index"],0)
        flipped = intervene(source,source,"reversed")
        self.assertEqual(choose(flipped,questions)[0]["result"]["index"],1)
        self.assertEqual(intervene(source,source,"empty"),bytes(BYTES))
        with self.assertRaises(ValueError):
            choose(out+b"0",questions)
