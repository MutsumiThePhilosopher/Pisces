from io import BytesIO
import importlib.util
import struct
import unittest

enabled = all(importlib.util.find_spec(k) for k in ("torch","numpy","safetensors","PIL"))
if enabled:
    import numpy as np
    from PIL import Image
    import torch
    from .sight import retina,Viewer
    from .sight_live import Actor,stream


@unittest.skipUnless(enabled,"torch + numpy + safe tensors + Pillow required")
class VisualTrial(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(23711)
        self.net = Viewer().eval()
        self.x = np.zeros((64,96,3),dtype=np.uint8)
        self.y = self.x.copy()
        self.y[4:12,37:71,0] = 132

    def test_all_regions_are_sensed_without_a_known_location(self):
        a = retina(self.x,self.y)
        b = retina(self.y,self.x)
        self.assertTrue(a[0].eq(0).all())
        self.assertTrue(a[1].eq(b[1]).all())
        self.assertGreater(float(a[1].sum()),0)
        changes = self.x.copy()
        changes[-1,-1] = 255
        self.assertGreater(float(retina(self.x,changes)[1].sum()),0)
        with self.assertRaises(ValueError):
            retina(self.x,self.y[:61])

    def test_stream_only_keeps_one_state_and_late_preference(self):
        actor = Actor(self.net)
        with self.assertRaises(ValueError):
            actor.select(0)
        a,b = retina(self.x,self.y),retina(self.y,self.x)
        self.assertEqual(actor.receive(a),128)
        self.assertEqual(actor.receive(b),128)
        with self.assertRaises(ValueError):
            actor.receive(b)
        v = actor.select(1)
        self.assertIsNone(actor.state)
        actor.receive(a)
        actor.receive(b)
        w = actor.select(0)
        self.assertEqual(v["answer"],w["answer"])
        self.assertEqual(v["forecast"],w["forecast"])
        self.assertNotEqual(v["p"],w["p"])

    def test_transport_forbids_result_annotations(self):
        def pack(frame):
            data = BytesIO()
            Image.fromarray(frame).save(data,format="PNG")
            raw = data.getvalue()
            return struct.pack(">I",len(raw))+raw
        sample = b"F"+pack(self.x)+pack(self.y)
        received = []
        stream([Actor(self.net)],BytesIO(sample+sample+b"1"),received.append)
        self.assertEqual(received[1],dict(bytes=[128]))
        self.assertEqual(set(received[-1]["proposals"][0]),{"answer","forecast","selected","p"})
        with self.assertRaises(ValueError):
            stream([Actor(self.net)],BytesIO(b"success"),received.append)
        with self.assertRaises(EOFError):
            stream([Actor(self.net)],BytesIO(sample),received.append)
