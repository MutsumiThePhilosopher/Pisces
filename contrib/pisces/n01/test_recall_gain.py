"""Evidence time, general addressing, and examiner stability."""
import unittest

import numpy as np
import torch

from . import recall,recall_gain as gain
from .surface_tabs import check_map


class TrainingSignals(unittest.TestCase):
    def test_next_receipt_only(self):
        seq = torch.tensor([52,120,80,120,120,0],dtype=torch.uint8)[None,:,None,None,None]
        x = gain.targets(seq,3)
        self.assertEqual(x.shape,(1,5,4))
        torch.testing.assert_close(x.sum(-1),torch.ones(1,5))
        self.assertEqual(x[0,0,0].item(),1.)
        self.assertGreater(x[0,2,2].item(),.98)
        self.assertEqual(x[0,2,1].item(),0.)
        self.assertEqual(x[0,3,0].item(),1.)
        seq[:,4:] = 99
        self.assertTrue(torch.equal(x[:,:3],gain.targets(seq,3)[:,:3]))
        self.assertEqual(gain.targets(seq,1)[...,0].min().item(),1.)

    def test_similar_effects_both_eligible(self):
        seq = torch.tensor([0,50,50,180,50],dtype=torch.uint8)[None,:,None,None,None]
        y = gain.targets(seq,3)
        self.assertGreater(y[0,3,1].item(),.45)
        self.assertEqual(y[0,3,1].item(),y[0,3,2].item())

    def test_spatial_ablation_leaves_appearance_path(self):
        torch.manual_seed(473)
        index = recall.Index(recall.Spec(width=6))
        past = torch.rand(2,4,7)
        action = torch.rand(2,7)
        keys = torch.randn(2,4,6)
        query = torch.randn(2,6)
        gain.forget_position(index)
        scores = index.weights(query,action,keys,past)
        past[:,:,:2] = torch.rand_like(past[:,:,:2])
        action[:,:2] = torch.rand_like(action[:,:2])
        self.assertTrue(torch.equal(index.weights(query,action,keys,past),scores))
        self.assertFalse(torch.equal(index.weights(query,action,keys.roll(1,1),past),scores))

    def test_examiner_requires_all_contacts(self):
        pages = [np.full((100,160,3),n,dtype=np.uint8) for n in (10,80,250)]
        actual = pages[2].copy()
        actual[:15] = 0
        after = [pages[2],pages[0],pages[1]]
        result = check_map(pages,after,actual,0)
        self.assertTrue(result["bijective"])
        self.assertEqual(result["mapping"],[1,2,0])
        self.assertFalse(check_map(pages,after,actual,1)["bijective"])
        self.assertFalse(check_map(pages,[*after[:2],after[1]],actual,0)["bijective"])


if __name__=="__main__":
    unittest.main()
