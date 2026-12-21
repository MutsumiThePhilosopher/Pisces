"""Finite-difference gradient verification for the NumPy fallback, no training."""
from pathlib import Path
import sys
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from models.numpy_baselines import Core
from p01_schema import event,query
from numpy_foundation import encode,read_loss_grad,predict

class NumPyGradientChecks(unittest.TestCase):
    def test_actual_forward_matches_cache(self):
        x=np.stack([event("SET",entity=2,value=1),event("REVISE",entity=3,value=2)])[None]
        mask=np.ones((1,2),bool)
        for k in ("gru","lstm","static","stateless"):
            m=Core(k,8,8)
            actual,_=encode(m,x,mask);traced,_=encode(m,x,mask,cache=True)
            for name in actual:np.testing.assert_allclose(actual[name],traced[name],atol=1e-7)

    def test_bptt_finite_difference(self):
        x=np.stack([event("SET",entity=2,value=1),event("REVISE",entity=3,value=2)])[None]
        mask=np.ones((1,2),bool)
        q=np.stack([query("VALUE",entity=2),query("VALUE",entity=3)])[None]
        y=np.array([[1,2]])
        for k in ("gru","lstm","static","stateless"):
            m=Core(k,8,8)
            def fn():
                s,cs=encode(m,x,mask,cache=True)
                return read_loss_grad(m,s,q,y,cs,mask)
            loss,z,g,dx=fn()
            if k=="stateless":self.assertEqual(float(np.linalg.norm(dx)),0.)
            else:self.assertGreater(float(np.linalg.norm(dx[:,0])),0.)
            for name,arr in g.items():
                # Use largest absolute analytic entry of each parameter group to
                # avoid near-zero finite-diff noise. All computations deterministic.
                i=np.unravel_index(np.abs(arr).argmax(),arr.shape)
                old=m.params[name][i].copy();eps=.003
                m.params[name][i]=old+eps;hi=fn()[0]
                m.params[name][i]=old-eps;lo=fn()[0]
                m.params[name][i]=old
                ref=(hi-lo)/(2*eps)
                self.assertLess(abs(ref-float(arr[i])),max(.001,abs(ref)*.03),(k,name,ref,float(arr[i])))
if __name__=="__main__":unittest.main()
