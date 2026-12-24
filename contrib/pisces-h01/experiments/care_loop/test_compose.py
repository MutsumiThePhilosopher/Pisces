import unittest
from ..care_cp0.contracts import Observation
from ..care_c021.contracts import Episode
from ..care_c021.utility import Feedback
from .compose import propose

class Compose(unittest.TestCase):
    def setUp(self):
        self.scope="synthetic"
        self.fields=(("a","new-x"),("b","new-y"))
        self.events=(Observation("g","p",self.scope,1,"goal","g0"),
                     Observation("a","p",self.scope,2,"a","new-x"),
                     Observation("b","p",self.scope,2,"b","new-y"))
        self.episodes=tuple(Episode(f"ep{i}-{j}",self.scope,(("a",f"v{i}"),("b",f"v{j}")),
                                    "g0",i!=j) for i in range(5) for j in range(5))
        self.feedback=tuple(Feedback(f"fb{i}",self.scope,"g0",self.fields,True)
                            for i in range(2))
        self.allowed={"a","b","g",*(e.ref for e in self.episodes),*(f.ref for f in self.feedback)}
    def run_case(self,allowed=None,feedback=None,events=None,episodes=None):
        return propose(self.events if events is None else events,
                       self.episodes if episodes is None else episodes,
                       self.feedback if feedback is None else feedback,
                       subject="p",scope=self.scope,now=5,goal_key="goal",
                       allowed_refs=self.allowed if allowed is None else allowed)
    def test_actual_learned_rule_and_utility(self):
        view=self.run_case()
        self.assertEqual(view.finding.status,"obstacle")
        self.assertEqual(view.decision.action,"ask_candidate")
        self.assertIsNotNone(view.opportunity)
        self.assertTrue(set(view.opportunity.refs)<=self.allowed)
        self.assertTrue(any(r.startswith("ep") for r in view.opportunity.refs))
    def test_no_current_goal_or_feedback_no_concern(self):
        self.assertIsNone(self.run_case(allowed=self.allowed-{"g"}).opportunity)
        self.assertIsNone(self.run_case(feedback=()).opportunity)
        self.assertIsNone(self.run_case(episodes=()).opportunity)
    def test_explicit_refusal(self):
        reject=Feedback("decline",self.scope,"g0",self.fields,None,True)
        outcome=self.run_case(allowed=self.allowed|{"decline"},feedback=(*self.feedback,reject))
        self.assertEqual(outcome.decision.reason,"explicit_goal_refusal")
        self.assertIsNone(outcome.opportunity)
    def test_retracted_learning_sources(self):
        allowed=self.allowed-{e.ref for e in self.episodes if e.outcome}
        self.assertIsNone(self.run_case(allowed=allowed).opportunity)
