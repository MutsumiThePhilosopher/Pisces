"""Tests for continuous read regularization and explicit language baselines."""
import importlib.util
import unittest


enabled = all(importlib.util.find_spec(x) for x in ("torch","safetensors","numpy"))
if enabled:
    import torch
    from .explicit import context,retrieve
    from .explicit_grade import project
    from .manifold import attract,fit,Smoothed
    from .native import Interface,NativeSpec
    from .backbone import file_id
    from . import seal


@unittest.skipUnless(enabled,"torch + safetensors + numpy required")
class Controls(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1289)
        torch.set_num_threads(1)

    def test_unsupervised_projection_and_cut(self):
        x = torch.randn(96,16)
        centers,count = fit(x,12,422)
        self.assertEqual(float(count.sum()),96)
        self.assertTrue(torch.equal(centers,fit(x,12,422)[0]))
        adapter = Interface(NativeSpec(16,16,.03))
        reader = Smoothed(adapter,centers,14.,.1)
        empty = torch.zeros_like(x[:4])
        torch.testing.assert_close(reader.project(empty),adapter.project(empty))
        torch.testing.assert_close(x,attract(x,centers,14.,1.))
        z = x[:4].clone().requires_grad_(True)
        read = reader.project(z)
        read[0,0,0].backward()
        self.assertTrue(float(z.grad[0].norm())>0)
        self.assertEqual(float(z.grad[1:].abs().sum()),0.)
        self.assertFalse(torch.allclose(read,adapter.project(x[:4])))
        with self.assertRaises(ValueError):
            fit(torch.ones(10,8),4,4731)

    def test_raw_and_retrieval_are_independent_of_held_labels(self):
        visible = ["卫生间检修","小镇音乐会第一场","存包柜","小镇音乐会加场","小镇音乐会的周边"]
        messages = tuple((v,5) for v in visible)
        q = "小镇音乐会"
        self.assertEqual(retrieve(visible,q,3),[1,3,4])
        history,kept,total = context(messages,q,"retrieved")
        self.assertEqual(kept,[1,3,4])
        self.assertEqual(history,"小镇音乐会第一场\n小镇音乐会加场\n小镇音乐会的周边\n")
        self.assertEqual(total,context(messages,q,"full")[2])
        self.assertEqual(context(messages,q,"none"),("",[],0))
        with self.assertRaises(ValueError):
            context([("无"*6000,0)],q,"full")

    def test_one_unchanged_question_per_intervention(self):
        ledger = dict(suite="dev",seed=19081,pairs=12,generator=file_id(seal.__file__))
        rows,inverse,answers,sources,roles = project(ledger)
        self.assertEqual(len(rows),24)
        self.assertEqual(list(roles),[0,1,2]*4)
        for i in range(0,len(rows),2):
            a,q = rows[inverse[i]]
            b,r = rows[inverse[i+1]]
            self.assertEqual(q,r)
            diff = [j for j,(x,y) in enumerate(zip(a,b)) if x!=y]
            self.assertEqual(diff,[sources[i]])
            self.assertNotEqual(answers[i],answers[i+1])
