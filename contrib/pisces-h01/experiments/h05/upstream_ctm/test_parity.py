"""Tests for the parity probe's data and intervention audit, CPU only."""
import unittest
import torch
from run_parity import bits,datasets,make_model,altered_ctm

class ParityProbeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
    def test_known_targets_without_model(self):
        # Least significant bit first; ±1 corresponds 0/1. Prefix negatives parity.
        x,y=bits(torch.tensor([0b0101]),4)
        self.assertEqual(x.tolist(),[[1.,-1.,1.,-1.]])
        self.assertEqual(y.tolist(),[[0,1,1,0]])
    def test_disjoint_partition(self):
        train,val,test,ood=datasets(16)
        sets=list(map(lambda t:set(t.tolist()),[train,val,test,ood]))
        for i in range(len(sets)):
            for j in range(i):
                self.assertFalse(sets[i]&sets[j])
        self.assertEqual(sum(map(len,sets)),65536)
    def test_original_intervention_identity_and_exact_freeze(self):
        torch.manual_seed(10)
        model=make_model("ctm",16,8,32).eval()
        x,_=bits(torch.tensor([234,175,857,3274]),16)
        with torch.no_grad():
            baseline,*_=model(x)
            same,_=altered_ctm(model,x,"identity")
            frozen,_=altered_ctm(model,x,"freeze")
        self.assertTrue(torch.allclose(baseline,same,rtol=1e-5,atol=1e-6))
        self.assertTrue(torch.equal(frozen,frozen[:,:,:1].expand_as(frozen)))
        self.assertTrue(torch.allclose(baseline[:,:,:1],frozen[:,:,:1],rtol=1e-5,atol=1e-6))
if __name__=="__main__":unittest.main(verbosity=2)
