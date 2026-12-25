import unittest
from dataclasses import replace
from . import test_inquiry
from .inquiry import propose_inquiry
from ..care_c021.utility import Feedback

class NovelInquiry(unittest.TestCase):
    def test_hypothetical_new_object_with_authorized_value_prior(self):
        b=test_inquiry.InquiryTests();b.setUp()
        b.events=[replace(e,value="novel-world-value") if e.key=="a" else e for e in b.events]
        prior=tuple(Feedback(f"novel-fb{i}",b.scope,"g0",(("a","novel-world-value"),),True)
                    for i in range(2))
        refs=b.allowed|{f.ref for f in prior}
        def choose(strategy):
            return propose_inquiry(b.events,b.episodes,prior,subject="p",scope=b.scope,now=5,
                          goal_key="goal",allowed_refs=refs,strategy=strategy)
        self.assertIsNone(choose("historical"))
        item=choose("counterfactual")
        self.assertIsNotNone(item)
        self.assertEqual(item.discriminator.kind,"hypothetical")
        self.assertEqual(item.discriminator.key,"b")
        self.assertIn("novel-world-value",item.discriminator.values)
    def test_no_feedback_new_object_still_no_asking(self):
        b=test_inquiry.InquiryTests();b.setUp()
        b.events=[replace(e,value="novel-world-value") if e.key=="a" else e for e in b.events]
        self.assertIsNone(propose_inquiry(b.events,b.episodes,(),subject="p",scope=b.scope,
                            now=5,goal_key="goal",allowed_refs=b.allowed,strategy="counterfactual"))
