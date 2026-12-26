"""L2 admission invariants, using unchanged C04 gate and synthetic effects."""
from dataclasses import replace
import unittest

from .contracts import Opportunity
from .concerns import reduce
from .intervention import Authority, Fixture, GoalCheck
from .pilot import Affordance
from .pilot_continuity import admit,execute_selected


def afford(key="draft",text="visible"):
    return Affordance("goal","prepare_draft",(("key",key),("text",text)),"draft",1.0)


class Continuity(unittest.TestCase):
    def setUp(self):
        self.ce=[];self.ae=[];self.ad=[]
        self.auth=Authority("scope",frozenset(("w1","w2","p1","p2","f1")),
                      frozenset(("prepare_draft","ask_user")),frozenset(("goal",)),5.0,
                      channels=frozenset(("synthetic_inbox",)),question_cap=2)
        self.op=Opportunity("concern","person","scope","goal",("w1","p1"),.7,.4,.6,.8,1)

    def admit(self,op=None,offers=None,world=("w1",),auth=None,now=1):
        return admit(self.op if op is None else op, (afford(),) if offers is None else offers,world,
                     self.ce,self.ae,self.ad,auth or self.auth,now=now)

    def execute(self,d,env,op=None,world=("w1",),auth=None,now=1):
        return execute_selected(d.admission,d.offer,op or self.op,world,self.ce,self.ae,self.ad,
                                auth or self.auth,env,now=now,current_offers=(d.offer,))

    def test_same_open_world_ignores_time_and_new_support(self):
        first=self.admit()
        self.assertEqual(first.reason,"new_world_opportunity")
        second=self.admit(replace(self.op,refs=("w1","p1","f1"),observed_at=2),now=2)
        self.assertEqual(second.reason,"same_open_world_opportunity")
        self.assertEqual(first.admission,second.admission)
        self.assertEqual((len(self.ad),len(self.ce)),(1,1))

    def test_terminal_same_effect_and_feedback_only_do_not_reopen(self):
        d=self.admit();env=Fixture("scope",{}, {"goal":GoalCheck("prepare_draft","draft","visible")})
        result,_=self.execute(d,env);self.assertTrue(result.verified)
        richer=replace(self.op,refs=("w1","p1","f1"),observed_at=2)
        self.assertEqual(self.admit(richer,now=2).reason,"terminal_or_accepted_effect")
        changed=replace(richer,refs=("w1","w2","p1","f1"))
        self.assertEqual(self.admit(changed,offers=(afford(text="new text"),),world=("w1","w2"),now=2).reason,
                         "terminal_or_accepted_effect")
        self.assertEqual(reduce(self.ce,"scope",2,self.auth.refs)[0].state,"resolved")
        self.assertEqual(len(env.effects),1)

    def test_new_world_and_distinct_effect_can_reopen(self):
        d=self.admit();env=Fixture("scope",{}, {"goal":GoalCheck("prepare_draft","draft","visible")})
        self.assertTrue(self.execute(d,env)[0].verified)
        old_world=replace(self.op,refs=("w1","p1","f1"),observed_at=2)
        self.assertEqual(self.admit(old_world,offers=(afford("draft2"),),now=2).reason,
                         "changed_target_without_new_world")
        new_world=replace(old_world,refs=("w1","w2","p1","f1"))
        d2=self.admit(new_world,offers=(afford("draft2"),),world=("w1","w2"),now=2)
        self.assertEqual(d2.reason,"new_world_opportunity")
        other=Fixture("scope",{}, {"goal":GoalCheck("prepare_draft","draft2","visible")})
        result,_=self.execute(d2,other,op=new_world,world=("w1","w2"),now=2)
        self.assertTrue(result.verified)
        self.assertEqual(len(other.effects),1)
        self.assertEqual(len([x for x in self.ae if x.kind=="accepted"]),2)

    def test_current_proof_reauthorization_not_inferred_from_feedback(self):
        self.admit()
        revoked=replace(self.auth,refs=self.auth.refs-{"p1"})
        replacement=replace(self.op,refs=("w1","p2","f1"),observed_at=2)
        self.assertEqual(self.admit(replacement,auth=revoked,now=2).reason,
                         "proof_basis_changed_without_new_world")
        self.assertEqual(len(self.ad),1)

    def test_no_feasible_offer_no_admission(self):
        self.assertEqual(self.admit(offers=()).reason,"no_public_offer")
        self.assertEqual(self.admit(auth=replace(self.auth,budget=0)).reason,"budget_exhausted")
        self.assertEqual(self.admit(world=("w2",)).reason,"world_or_proof_not_current")
        self.assertEqual(self.admit(auth=replace(self.auth,goals=frozenset())).reason,"scope_goal_not_authorized")
        self.assertFalse(self.ce);self.assertFalse(self.ae);self.assertFalse(self.ad)

    def test_execution_rechecks_lease_and_proof(self):
        d=self.admit();env=Fixture("scope",{}, {"goal":GoalCheck("prepare_draft","draft","visible")})
        result,reason=self.execute(d,env,auth=replace(self.auth,refs=self.auth.refs-{"w1"}))
        self.assertIsNone(result);self.assertEqual(reason,"world_or_proof_not_current")
        self.assertFalse(env.effects)

    def test_unknown_and_refusal_quarantine_distinct_effect(self):
        for rejected in (False,True):
            with self.subTest(rejected=rejected):
                self.setUp()
                ask=Affordance("goal","ask_user",(("key","q"),("channel","synthetic_inbox"),
                               ("question","Which value is current?")),"answer",.5)
                d=self.admit(offers=(ask,))
                env=Fixture("scope",{}, {"goal":GoalCheck("ask_user","q","answer","Which value is current?")},
                            responses={"q":None},refusals=frozenset(("q",)) if rejected else frozenset())
                result,_=self.execute(d,env)
                self.assertEqual(result.state,"declined" if rejected else "unknown")
                fresh=replace(self.op,refs=("w1","w2","p1"),observed_at=2)
                self.assertEqual(self.admit(fresh,world=("w1","w2"),now=2).reason,
                                 "goal_declined" if rejected else "goal_unresolved_quarantine")
                self.assertEqual(len(env.messages),1)


if __name__=="__main__":unittest.main()
