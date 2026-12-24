import unittest
from dataclasses import replace
from . import test_compose
from ..care_c021.utility import Feedback
from .inquiry import propose_inquiry,consume_synthetic_answer
from .compose import propose
from .pilot import pulse,Affordance
from .intervention import Authority,Fixture,GoalCheck

class InquiryTests(unittest.TestCase):
    def setUp(self):
        s=test_compose.Compose();s.setUp()
        self.scope=s.scope;self.episodes=s.episodes
        # Prior conversation expressed a standing goal and known first fact;
        # later observation explicitly marks a necessary detail unknown. No
        # action is requested now. Real answer only lives in sealed fixture.
        self.events=[replace(e,value="v0") if e.key=="a" else replace(e,value=None)
                     if e.key=="b" else e for e in s.events]
        self.feedback=[Feedback("ask1",self.scope,"g0",(("a","v0"),),True),
                       Feedback("ask2",self.scope,"g0",(("a","v0"),),True),
                       Feedback("help1",self.scope,"g0",(("a","v0"),("b","v1")),True),
                       Feedback("help2",self.scope,"g0",(("a","v0"),("b","v1")),True)]
        self.allowed=set(s.allowed)|{f.ref for f in self.feedback}
        self.concerns=[];self.actions=[]
        self.auth=Authority(self.scope,frozenset(self.allowed),frozenset({"ask_user","prepare_draft"}),
                            frozenset({"g0"}),2,channels=frozenset({"synthetic_inbox"}),question_cap=1)
    def inquiry(self,allowed=None,feedback=None):
        return propose_inquiry(self.events,self.episodes,self.feedback if feedback is None else feedback,
                               subject="p",scope=self.scope,now=5,goal_key="goal",
                               allowed_refs=self.allowed if allowed is None else allowed)
    def ask(self,response,authority=None):
        q=self.inquiry()
        self.assertIsNotNone(q)
        # Independent evaluator expectation: exact known necessary field; the
        # policy-generated target/question is not copied from its candidate.
        check=GoalCheck("ask_user","q-3e23e8160039594a33894f65",response or "",
                        "Could you clarify the current value of b?")
        fixture=Fixture(self.scope,{},{"g0":check},responses={check.key:response})
        _,result=pulse(q.opportunity,(q.offer,),self.concerns,self.actions,
                       authority or self.auth,fixture,now=5)
        return q,fixture,result
    def test_necessary_question_then_unrequested_help(self):
        q,fixture,result=self.ask("v1")
        self.assertEqual(q.discriminator.key,"b")
        self.assertEqual(set(q.discriminator.predictions),{"clear","obstacle"})
        self.assertEqual(result.state,"succeeded")
        self.assertEqual(len(fixture.messages),1)
        answer=consume_synthetic_answer(q,result,fixture,subject="p",scope=self.scope,at=6,
                                        allowed_action_ids={result.action_id})
        self.assertIsNotNone(answer)
        self.assertEqual(answer.value,"v1")
        self.events.append(answer);self.allowed.add(answer.ref)
        view=propose(self.events,self.episodes,self.feedback,subject="p",scope=self.scope,
                     now=6,goal_key="goal",allowed_refs=self.allowed,engine="partition")
        self.assertEqual(view.finding.status,"obstacle")
        self.assertIsNotNone(view.opportunity)
        # Visible synthetic affordance and separately authored verifier.
        # Generator receives no fixture goal check or hidden alternate answer.
        offer=Affordance("g0","prepare_draft",(("key","note"),("text","suggested alternative")),
                         "draft ready",1.0)
        tools=Fixture(self.scope,{},{"g0":GoalCheck("prepare_draft","note","suggested alternative")})
        auth=replace(self.auth,refs=frozenset(self.allowed))
        _,done=pulse(view.opportunity,(offer,),self.concerns,self.actions,auth,tools,now=6)
        self.assertEqual(done.state,"succeeded")
        self.assertEqual(tools.drafts["note"],"suggested alternative")
        self.assertEqual(len([r for r in self.actions if r.kind=="accepted"]),2)
        self.assertEqual(sum(r.cost for r in self.actions if r.kind=="accepted"),1.5)
        self.assertEqual(len(fixture.messages),1)
    def test_answer_clear_no_help(self):
        q,fixture,result=self.ask("v0")
        answer=consume_synthetic_answer(q,result,fixture,subject="p",scope=self.scope,at=6,
                                        allowed_action_ids={result.action_id})
        self.events.append(answer);self.allowed.add(answer.ref)
        view=propose(self.events,self.episodes,self.feedback,subject="p",scope=self.scope,
                     now=6,goal_key="goal",allowed_refs=self.allowed,engine="partition")
        self.assertEqual(view.finding.status,"clear")
        self.assertIsNone(view.opportunity)
    def test_no_utility_or_goal_no_question(self):
        self.assertIsNone(self.inquiry(feedback=()))
        self.assertIsNone(self.inquiry(allowed=self.allowed-{"g"}))
    def test_no_response_not_truth(self):
        q,fixture,result=self.ask(None)
        self.assertEqual(result.state,"unknown")
        self.assertIsNone(consume_synthetic_answer(q,result,fixture,subject="p",scope=self.scope,
                         at=6,allowed_action_ids={result.action_id}))
        self.assertEqual(len(fixture.messages),1)
    def test_quiet_no_question(self):
        _,fixture,result=self.ask("v1",authority=replace(self.auth,quiet_until=10))
        self.assertEqual(result.state,"wait")
        self.assertEqual(fixture.messages,[])
