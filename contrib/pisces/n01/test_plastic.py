import importlib.util
import unittest

if importlib.util.find_spec("numpy"):
    import numpy as np
    from .plastic import Matrix


@unittest.skipUnless(importlib.util.find_spec("numpy"),"requires NumPy")
class FastMemory(unittest.TestCase):
    def test_update_replaces_only_parallel_component(self):
        f = Matrix(1,2,2)
        f.feedback([[0,3]],[[.5,.8]],1.)
        f.feedback([[2,0]],[[1.,0]],1.)
        f.feedback([[1,0]],[[0.,2]],.5)
        np.testing.assert_allclose(f.read([[1.,0]]),[[.5,1.]])
        np.testing.assert_allclose(f.read([[0.,1]]),[[.5,.8]])

    def test_no_internal_aging_or_unobserved_update(self):
        f = Matrix(4,64,64)
        rng = np.random.default_rng(82)
        a,b = rng.normal(size=(2,4,64))
        f.feedback(a,b,1.)
        before = f.f.copy()
        self.assertEqual(before.nbytes,65536)
        for _ in range(32):
            f.advance(0.,30.)
            f.feedback(a,b,0.)
            f.read(b)
        np.testing.assert_array_equal(f.f,before)
        f.advance(30.,30.)
        np.testing.assert_allclose(f.f,before*.5)

    def test_bad_updates_leave_state_intact(self):
        f = Matrix(1,1,1)
        for key,value,weight in (([[0]],[[1]],.1),([[1]],[[float("nan")]],.4),([[1]],[[0]],2.)):
            with self.assertRaises(ValueError):
                f.feedback(key,value,weight)
        np.testing.assert_array_equal(f.f,0.)
