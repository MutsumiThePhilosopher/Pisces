"""Actual component composition; synthetic fixtures only."""
import unittest
from dataclasses import replace
from . import test_compose
from .pilot import Affordance, pulse
from .intervention import Authority, Fixture, GoalCheck
from .concerns import reduce

class Pilot(unittest.TestCase):
    def setUp(self):
        source=test_compose.Compose(); source.setUp()
        self.view=source.run_case()
        self.o=self.view.opportunity
        self.env=Fixture("synthetic",{},{"g0":GoalCheck("prepare_draft","note","visible public text")})
        self.auth=Authority("synthetic",frozenset(source.allowed),frozenset({"prepare_draft"}),
                            frozenset({"g0"}),2)
        self.aff=(Affordance("g0","prepare_draft",(("key","note"),("text","visible public text")),
                             "draft prepared",1.0),)
        self.events=[];self.actions=[]
    def step(self,now=5,**kw):
        return pulse(kw.pop("opportunity",self.o),kw.pop("affordances",self.aff),
                     self.events,self.actions,kw.pop("authority",self.auth),self.env,now=now,**kw)
    def test_no_task_trigger_persisted_care_and_actual_effect(self):
        # A competing activity wins first; the concern survives a new host list.
        higher=dict(id="other",kind="observation",scope=("synthetic",),refs=("g",),
                    priority=5,body="unrelated")
        board,result=self.step(other_candidates=(higher,))
        self.assertIsNone(result);self.assertFalse(self.env.drafts)
        self.events=list(self.events);self.actions=list(self.actions)
        board,result=self.step(6)
        self.assertEqual(result.state,"succeeded")
        self.assertEqual(self.env.drafts["note"],"visible public text")
        self.assertEqual(len(self.env.effects),1)
        self.assertEqual(reduce(self.events,"synthetic",6,self.auth.refs)[0].state,"resolved")
        board,result=self.step(7)
        self.assertIsNone(result);self.assertEqual(len(self.env.effects),1)
    def test_no_prior_value_no_requested_action(self):
        self.step(opportunity=None)
        self.assertFalse(self.env.effects)
    def test_scope_revoked_before_action(self):
        _,result=self.step(authority=replace(self.auth,refs=self.auth.refs-{"g"}))
        self.assertIsNone(result);self.assertFalse(self.env.effects)
    def test_refusal(self):
        _,result=self.step(authority=replace(self.auth,declined_goals=frozenset({"g0"})))
        self.assertEqual(result.state,"denied");self.assertFalse(self.env.effects)
    def test_actual_synthetic_message_no_real_send(self):
        self.auth=replace(self.auth,operations=frozenset({"ask_user"}),
                          channels=frozenset({"synthetic_inbox"}),question_cap=1)
        self.env=Fixture("synthetic",{},{"g0":GoalCheck("ask_user","q","answer","Which detail is current?")},
                         responses={"q":"answer"})
        self.aff=(Affordance("g0","ask_user",(("key","q"),("question","Which detail is current?"),
                  ("channel","synthetic_inbox")),"reply received",.5),)
        _,result=self.step()
        self.assertEqual(result.state,"succeeded")
        self.assertEqual(self.env.messages[0].response,"answer")
        self.step(6)
        self.assertEqual(len(self.env.messages),1)
    def test_independent_goal_verification_not_candidate_text(self):
        self.env=Fixture("synthetic",{},{"g0":GoalCheck("prepare_draft","note","different independently needed text")})
        _,result=self.step()
        self.assertEqual(result.state,"failed")
        self.assertNotEqual(reduce(self.events,"synthetic",5,self.auth.refs)[0].state,"resolved")
