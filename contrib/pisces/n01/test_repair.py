import unittest

from .repair import Attempts, Outcome


class Adaptation(unittest.TestCase):
    def test_learning_from_different_consequences_without_label_mapping(self):
        learner = Attempts()
        observed = []
        for signal in [("import",),("call",)]*3:
            ticket,action,confidence = learner.request(signal)
            success = (signal[0]=="call")==bool(action)
            learner.observe(Outcome(ticket,signal,action,success))
            observed.append((action,success))
        self.assertEqual(observed,[(0,True),(0,False),(0,True),(1,True),(0,True),(1,True)])
        self.assertEqual(learner.n,6)

    def test_receipts_are_consumed_once_and_cannot_update_another_request(self):
        learner = Attempts()
        key = ("same",)
        ticket,action,votes = learner.request(key)
        self.assertEqual(votes,(.5,.5))
        with self.assertRaises(ValueError):
            learner.request(key)
        for bad in [Outcome(0,(),0,True),Outcome(0,key,1,True),Outcome(0,key,0,1)]:
            with self.assertRaises(ValueError):
                learner.observe(bad)
        receipt = Outcome(ticket,key,action,True)
        learner.observe(receipt)
        with self.assertRaises(ValueError):
            learner.observe(receipt)
        self.assertEqual(learner.request(key),(1,action,(2./3,.5)))
        with self.assertRaises(ValueError):
            learner.observe(receipt)
        learner.observe(Outcome(1,key,action,False))
        self.assertEqual(learner.request(()),(2,0,(.5,.5)))
