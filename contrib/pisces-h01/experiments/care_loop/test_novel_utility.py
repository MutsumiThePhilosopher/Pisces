import unittest
from . import test_compose
from ..care_c021.utility import Feedback
from .compose import propose

class NovelUtility(unittest.TestCase):
    def test_transfer_optional_and_exact_default(self):
        s=test_compose.Compose();s.setUp()
        # Independent feedback about benefit in earlier contexts: beneficial
        # if observed fields differ; real current context uses novel values.
        fb=tuple(Feedback(f"newfb-{i}-{j}",s.scope,"g0",
                          (("a",f"v{i}"),("b",f"v{j}")),i!=j)
                 for i in range(5) for j in range(5))
        allowed=s.allowed|{f.ref for f in fb}
        def call(mode):
            return propose(s.events,s.episodes,fb,subject="p",scope=s.scope,now=5,
                           goal_key="goal",allowed_refs=allowed,engine="partition",utility_mode=mode)
        self.assertIsNone(call("exact").opportunity)
        view=call("transfer")
        self.assertEqual(view.decision.reason,"validated_typed_benefit_transfer")
        self.assertIsNotNone(view.opportunity)
