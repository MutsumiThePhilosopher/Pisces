import importlib.util
import unittest

if importlib.util.find_spec("numpy"):
    import numpy as np
    from .epistemic import empirical, plan


@unittest.skipUnless(importlib.util.find_spec("numpy"),"requires NumPy")
class Planning(unittest.TestCase):
    def setUp(self):
        self.before = np.array([[[0.,1.],[1.,0.]]])
        self.after = np.repeat(self.before[:,:,None,:],2,axis=2)

    def test_fair_random_pixels_do_not_reveal_the_answer(self):
        view = np.full((1,2,2),.25)
        x = plan(view,self.before,self.after)
        self.assertEqual(float(x.gain[0]),0.)
        self.assertEqual(float(x.direct_loss[0]),.5)
        self.assertEqual(float(x.after_loss[0]),.5)
        self.assertFalse(x.choose(0.)[0])

    def test_perfect_view_values_information_once(self):
        x = plan(np.eye(2)[None]*.5,self.before,self.after)
        self.assertAlmostEqual(x.gain[0],np.log(2.))
        self.assertEqual(x.after_loss[0],0.)
        self.assertFalse(x.choose(.6,0.)[0])
        self.assertTrue(x.choose(.6,1.)[0])
        self.assertFalse(x.choose(2.)[0])
        np.testing.assert_array_equal(x.conditional,[[0,1]])

    def test_preferences_change_decisions_not_the_forecast(self):
        joint = np.array([[[.35,.15],[.1,.4]]])
        one = plan(joint,self.before,self.after)
        two = plan(joint,1-self.before,1-self.after)
        for a in ("prior","probability","posterior","gain"):
            np.testing.assert_allclose(getattr(one,a),getattr(two,a))
        self.assertFalse(np.array_equal(one.conditional,two.conditional))

    def test_duplicate_or_unavailable_signal_is_not_new_evidence(self):
        q = np.array([[[.45,0],[.55,0]]])
        result = plan(q,self.before,self.after)
        self.assertEqual(float(result.gain[0]),0.)
        self.assertFalse(result.choose(.01)[0])
        self.assertTrue(np.isfinite(result.posterior).all())

    def test_identical_current_observations_cannot_select_by_hidden_answer(self):
        known = np.arange(6).reshape(6,1)
        ref = np.array([1,1,0,1,0,0])
        losses = self.before[0][ref]
        result = empirical(np.array([[.5],[.5]]),known,ref,ref,losses,self.before[0],2,2,k=6)
        np.testing.assert_allclose(result.prior,[ [.5,.5], [.5,.5] ])
        np.testing.assert_array_equal(result.conditional,[[0,1],[0,1]])
        self.assertAlmostEqual(result.gain[0],np.log(2.))

    def test_rejects_impossible_probabilities_and_negative_cost(self):
        with self.assertRaises(ValueError):
            plan(np.zeros((1,2,2)),self.before,self.after)
        with self.assertRaises(ValueError):
            plan(np.eye(2)[None]*.5,self.before,self.after).choose(-1.)
