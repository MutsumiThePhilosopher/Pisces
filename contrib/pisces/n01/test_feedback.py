import importlib.util
import unittest

if importlib.util.find_spec("numpy"):
    import numpy as np
    from .feedback import Disclosure,Estimate,Feedback
    from .service import Status


@unittest.skipUnless(importlib.util.find_spec("numpy"),"requires numpy")
class Adaptation(unittest.TestCase):
    def setUp(self):
        unit = np.ones((1,2),dtype=np.float32)
        self.stats = Estimate(unit*.6,unit*.8,unit,unit*0.,np.array([[.05,.06]]),unit.astype(bool))
        self.query = np.array([.4,.8,-.7,.3])
        self.failed = Disclosure(Status.RETURNED,True,True,0)
        self.no_access = Disclosure(Status.REJECTED,False,True,1)
        self.no_page = Disclosure(Status.RETURNED,True,False,None)

    def issue(self,model):
        return model.propose(self.stats,0,self.query,.45)

    def test_visible_failure_changes_a_future_route_not_the_current_outcome(self):
        for mode in ("matrix","scalar"):
            memory = Feedback(4,mode)
            old = self.issue(memory)
            self.assertEqual(old.route,1)
            self.assertTrue(old.adopt)
            self.assertFalse(memory.memory.f.any())
            memory.settle(old,self.failed)
            new = self.issue(memory)
            self.assertEqual(new.route,2)
            self.assertEqual(memory.updates,1)

    def test_no_label_on_unexecuted_or_withheld_pages(self):
        memory = Feedback(4)
        for outcome in (self.no_access,self.no_page,Disclosure(Status.TIMEOUT,False,True,0),
                        Disclosure(Status.RETURNED,False,True,0)):
            memory.settle(self.issue(memory),outcome)
            self.assertFalse(memory.memory.f.any())
        self.assertEqual(memory.updates,0)
        with self.assertRaises(ValueError):
            Disclosure(Status.TIMEOUT,True,True,1)
        with self.assertRaises(ValueError):
            Disclosure(Status.RETURNED,True,False,1)

    def test_unrelated_feedback_or_replayed_receipt_does_not_update_the_same_key(self):
        memory = Feedback(4,"other_tool")
        ticket = self.issue(memory)
        with self.assertRaises(ValueError):
            self.issue(memory)
        memory.settle(ticket,self.failed)
        with self.assertRaises(ValueError):
            memory.settle(ticket,self.failed)
        self.assertEqual(memory.updates,1)
        self.assertEqual(self.issue(memory).route,1)
        self.assertFalse(memory.memory.f[0,0,:memory.width].any())

    def test_counterfactual_persistence_and_decay(self):
        for mode in ("frozen","lagged"):
            memory = Feedback(4,mode)
            memory.settle(self.issue(memory),self.failed)
            self.assertFalse(memory.memory.f.any())
        memory = Feedback(4,half_life=80.)
        memory.settle(self.issue(memory),self.failed)
        before = memory.memory.f.copy()
        memory.age(0.)
        np.testing.assert_array_equal(memory.memory.f,before)
        memory.age(80.)
        np.testing.assert_allclose(memory.memory.f,before*.5)
