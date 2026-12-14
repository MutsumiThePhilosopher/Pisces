import importlib.util
import unittest

enabled = all(importlib.util.find_spec(k) for k in ("torch","numpy","safetensors"))
if enabled:
    import torch

    from .file_cell import Choice,Project
    from .file_practice import arrange,coordinates,projectors,ridge


@unittest.skipUnless(enabled,"torch + numpy + safetensors required")
class EffectLearning(unittest.TestCase):
    def setUp(self):
        self.layout = [3,4,2]
        self.keys = torch.cartesian_prod(torch.arange(3),3+torch.arange(4),7+torch.arange(2)).T
        self.grid = arrange(self.keys,self.layout)

    def test_grouping_uses_observations_not_arrival_order(self):
        order = torch.randperm(24)
        self.assertTrue(torch.equal(order[arrange(self.keys[:,order],self.layout)],self.grid))
        wrong = self.keys.clone()
        wrong[:,0] = wrong[:,5]
        with self.assertRaises(ValueError):
            arrange(wrong,self.layout)

    def test_changing_action_and_word_labels_preserves_both_physical_projections(self):
        raw = (torch.arange(12)[:,None].repeat(1,2).flatten()[:,None]>>torch.tensor([0,1]))%2
        a = Choice(torch.zeros(24,dtype=torch.long),raw.float(),torch.arange(24)%3)
        b = Choice((a.word+1)%4,a.forecast,torch.zeros_like(a.action))
        m,n = [projectors(self.grid,x) for x in (a,b)]
        self.assertTrue(all(torch.equal(m[i],n[i]) for i in (0,1)))
        self.assertFalse(torch.equal(m[2],n[2]))
        raw[0,0] = 1-raw[0,0]
        with self.assertRaises(ValueError):
            projectors(self.grid,Choice(a.word,raw.float(),a.action))

    def test_compression_keeps_distances_within_rank(self):
        x = torch.eye(8)
        y,rank = coordinates(x,343,12)
        self.assertEqual(rank,7)
        self.assertTrue(torch.allclose(torch.cdist(x.double(),x.double())/8**.5,torch.cdist(y,y)))
        z = Project(1,8,12)
        z.center(x[:,None])
        info = ridge(z,x[:,None],x,77,.0001)
        self.assertLess(info["relative_error"],1.e-6)
        self.assertFalse(z.map[0].weight.requires_grad)
        with self.assertRaises(ValueError):
            coordinates(torch.ones(8,4),918,16)
