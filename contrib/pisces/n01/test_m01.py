"""Protocol regressions for ordinary small changes, resource reads and abstention.

Keep personal sensory material out of the repository. Whole-session verification
uses the user's own private recordings with m01_review.
"""
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
import torch

from . import homeostasis,intent,neural_view,passive_source,physiology,temporal_detail,vantage


def display(pixels):
    h,w,_ = pixels.shape
    raw = np.zeros((h,w,4),np.uint8)
    raw[:,:,:3] = pixels[:,:,::-1]
    return struct.pack(">25I",100,7,2,24,w,h,0,0,32,0,32,32,4*w,4,
                       0xff0000,0xff00,0xff,*([0]*8))+raw.tobytes()


class Measured(unittest.TestCase):
    def test_area_and_native_keep_narrow_changes(self):
        before = np.zeros((900,1440,3),np.uint8)
        after = before.copy()
        after[620:640,560,:] = 250
        after[16:25,1350,:] = 215
        a,b = display(before),display(after)
        self.assertEqual(passive_source.sample(a),passive_source.sample(b))
        prior,_ = passive_source.native(a,None)
        blank = passive_source.reduce_display(prior,None,None)
        state,d = passive_source.native(b,prior)
        self.assertEqual(d["pixels"],29)
        self.assertEqual(len(d["extra"]),1)
        produced = passive_source.reduce_display(state,blank,d)
        self.assertNotEqual(produced,blank)
        expected = after.reshape(100,9,160,9,3).mean((1,3)).round().astype(np.uint8)
        self.assertEqual(produced,expected.tobytes())
        self.assertEqual(len(temporal_detail.components(d,(1440,900))),2)

    def test_two_pixel_centroid(self):
        a = np.full((100,160,3),20,np.uint8)
        b = a.copy()
        b[69:71,62] = 64
        z = vantage.regions(a,b)
        self.assertEqual(z["area"],2)
        self.assertEqual(z["focus"],2)
        self.assertAlmostEqual(z["x"],62.5/160,places=5)
        self.assertAlmostEqual(z["y"],.70,places=5)

    def test_history_breaks_on_missing_resource(self):
        def read(i,x):
            return physiology.InteroceptionEvent("free","working-volume","bytes",x,
                   i*1000000,coverage=0. if x is None else 1.)
        history = [read(1,90),read(2,60),read(3,50)]
        self.assertEqual(physiology.forecast(history,10,5)["status"],"exposed")
        history.append(read(4,None))
        self.assertEqual(physiology.forecast(history,10,5)["status"],"missing")
        self.assertEqual(physiology.forecast(history+[read(5,60)],10,5)["status"],"short_history")
        self.assertEqual(physiology.admission(history,{("free","working-volume","bytes"):10}),"missing")

    def test_learning_need_cites_sense(self):
        vitals = [physiology.InteroceptionEvent(*key,2*floor,1) for key,floor in homeostasis.BOUND.items()]
        state = homeostasis.Situation().update("body",1.,vitals,dict(active=1,covered=True),
                                               None,1.,False,"sensed")
        self.assertEqual(state["needs"][0]["evidence"],("sensed",))
        self.assertEqual(state["needs"][0]["kind"],"learning")

    def test_opaque_visual_reference(self):
        t = torch.zeros(2,128,dtype=torch.bfloat16)
        z = neural_view.Imprint("view","source","model",(1,2,4),t,neural_view.signature(t))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            z.persist(root)
            meta = z.descriptor()
            restored = neural_view.recover(root,meta)
            self.assertTrue(torch.equal(z.code,restored.code))
            z.code[0,1] = 1
            with self.assertRaises(ValueError):
                z.validate()

    def test_receipt_not_permission(self):
        self.assertEqual(intent.plan('["WAIT","","",""]')["action"],"WAIT")
        self.assertIsNone(intent.plan('["READ","","",""]'))
        self.assertIsNone(intent.plan('["send","","",""]'))


if __name__=="__main__":
    unittest.main()
