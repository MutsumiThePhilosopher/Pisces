"""Acquisition decisions can precede both the paid pixels and the later preference."""
import importlib.util
from io import BytesIO
import struct
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest


enabled = all(importlib.util.find_spec(k) for k in ("torch","numpy","safetensors","PIL"))
if enabled:
    import numpy as np
    from PIL import Image
    import torch
    from . import second,second_data,second_live,sight
    from .file_cell import objective,Choice


@unittest.skipUnless(enabled,"torch + numpy + safetensors + Pillow required")
class Revisit(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31733)
        torch.set_num_threads(1)
        self.model = second.Observer(sight.Viewer(),6).eval()
        low = np.zeros((48,44,3),dtype=np.uint8)
        high = low.copy()
        high[12:-1,:,1] = 128
        self.x = sight.retina(low,high)
        self.fresh = second_data.fresh(high)

        def png(x):
            data = BytesIO()
            Image.fromarray(x).save(data,format="PNG")
            return struct.pack(">I",len(data.getvalue()))+data.getvalue()
        self.pair = png(high)+png(low)
        self.prefix = b"F"+self.pair+b"E"+struct.pack(">d",.045)+self.pair
        self.refresh = b"V"+png(low)

    def test_no_unrequested_pixels_even_on_malformed_data(self):
        self.model.risk.coef.zero_()
        seen = []
        actor = second_live.Standby(self.model)
        with self.assertRaises(ValueError):
            second_live.stream(actor,BytesIO(self.prefix+b"V"),seen.append)
        self.assertEqual(seen[-1],dict(bytes=128,value=0.,requested=False))
        with self.assertRaises(ValueError):
            actor.update(self.fresh)
        actor.select(0)
        self.assertIsNone(actor.state)
        with self.assertRaises(ValueError):
            actor.decide(self.x,0.)
        with self.assertRaises(EOFError):
            second_live.stream(actor,BytesIO(self.prefix),seen.append)

    def test_retain_only_first_state_when_waiting(self):
        actor = second_live.Standby(self.model)
        actor.receive(self.x)
        old = actor.state.clone()
        self.assertTrue(actor.decide(self.x,.07)["requested"])
        self.assertTrue(torch.equal(old,actor.state))
        with self.assertRaises(ValueError):
            actor.select(1)
        self.assertEqual(actor.update(self.fresh),128)
        with self.assertRaises(ValueError):
            actor.update(self.fresh)
        actor.select(1)
        self.assertIsNone(actor.state)
        with self.assertRaises(ValueError):
            second_live.stream(actor,BytesIO(self.prefix+b"0"),lambda _:None)

    def test_first_response_precedes_delayed_view_and_preference(self):
        reports = []
        for pref in (b"0",b"1"):
            answers = []
            actor = second_live.Standby(self.model)
            second_live.stream(actor,BytesIO(self.prefix+self.refresh+pref),answers.append)
            reports.append(answers)
        self.assertEqual(reports[0][:-1],reports[1][:-1])
        for key in ("answer","forecast"):
            self.assertEqual(*(r[-1]["proposals"][0][key] for r in reports))

    def test_backpropagation_does_not_change_old_policy_head(self):
        net = self.model
        x = self.x[None].clone().requires_grad_()
        old = net.initial(x)
        late = self.fresh[None].clone().requires_grad_()
        final = net.freshen(old,late)
        truth = Choice(torch.tensor([2]),torch.tensor([[1.,1.]]),torch.tensor([1]))
        objective(net.decide(final,torch.tensor([1])),truth).backward()
        self.assertGreater(float(x.grad.norm()*late.grad.norm()),0)
        self.assertTrue(all(p.grad is None for p in net.core.head.parameters()))

    def test_delay_and_fit_require_finite_observations(self):
        past = self.model.initial(self.x[None])
        for elapsed in (float("nan"),-1.,float("inf")):
            with self.assertRaises(ValueError):
                self.model.early(past,self.x[None],torch.tensor([elapsed]))
        with self.assertRaises(ValueError):
            self.model.risk.fit(torch.zeros(6,7),torch.tensor([0.,0.,0.,0.,0.,1.1]))

    def test_counterfactual_and_serialization(self):
        x = torch.randn(6,7)
        gain = torch.tensor([0.,1.,1.,-1.,0.,1.])
        self.model.risk.fit(x,gain)
        with TemporaryDirectory() as temp:
            path = Path(temp)/"look.safetensors"
            second.save(self.model,path,{})
            fresh,_ = second.read(path)
            self.assertTrue(torch.equal(fresh.risk(x),self.model.risk(x)))
        self.assertEqual(int(second_data.strongest(torch.zeros(7),4).sum()),4)
        self.assertEqual(second_data.estimate(gain,[0,0,0,1,1,1])["titles"],2)
