"""Use actual C04 fixture execution and both frozen downstream selectors."""
from dataclasses import replace
import unittest

from ..care_c021.contracts import Case,Finding
from ..care_c021.utility import assess,train_feedback
from .action_choice import select_action
from .contracts import Candidate,Concern
from .feedback_bridge import BeforeActionContext,BenefitReceipt,action_record_ref,project_feedback
from .intervention import Authority,Fixture,GoalCheck,execute
from .pilot import Affordance


SCOPE="synthetic"
GOAL="g"
CTX=(("a","opaque-x"),("b","opaque-y"))


def action(i,op,journal,*,decline=False):
    at=2+i
    key=f"key{i}"
    refs=(f"before{i}",)
    text="test text"
    if op=="prepare_draft":
        args=(("key",key),("text",text));cost=1.
        fixture=Fixture(SCOPE,{},{GOAL:GoalCheck(op,key,text)})
    elif op=="check_info":
        args=(("key",key),);cost=.5
        fixture=Fixture(SCOPE,{key:text},{GOAL:GoalCheck(op,key,text)})
    else:
        args=(("key",key),("question","test question"),("channel","synthetic_inbox"));cost=.5
        fixture=Fixture(SCOPE,{},{GOAL:GoalCheck(op,key,"test response","test question")},
                        responses={key:"test response"} if not decline else None,
                        refusals=frozenset({key}) if decline else frozenset())
    auth=Authority(SCOPE,frozenset(refs),frozenset({op}),frozenset({GOAL}),100,
                   channels=frozenset({"synthetic_inbox"}),question_cap=10)
    c=Concern(f"concern{i}","p",SCOPE,GOAL,refs,"active",.8,0,at-1)
    candidate=Candidate(f"action{i}",c.id,SCOPE,GOAL,refs,op,args,"effect",cost,at+1)
    outcome=execute(candidate,c,auth,fixture,journal,now=at,utility_verified=True)
    a,t=journal[-2:]
    if decline:
        assert outcome.state=="declined"
    else:
        assert outcome.state=="succeeded"
    assert len(fixture.effects)==1
    context=BeforeActionContext(f"ctx{i}",a.action_id,SCOPE,GOAL,op,a.signature,at-1,CTX,refs)
    benefit=BenefitReceipt(f"benefit{i}",a.action_id,SCOPE,GOAL,op,a.signature,at+1,
                           "user","beneficial",(f"observed{i}",),True)
    allowed={*refs,action_record_ref(a),action_record_ref(t),context.ref,benefit.ref,*benefit.evidence_refs}
    return context,benefit,allowed


def history(n=6):
    journal=[];contexts=[];receipts=[];allowed=set()
    for i in range(n):
        c,r,a=action(i,"prepare_draft" if i<3 else "check_info",journal)
        if i>=3:
            r=replace(r,outcome="not_beneficial")
        contexts.append(c);receipts.append(r);allowed.update(a)
    return journal,tuple(contexts),tuple(receipts),frozenset(allowed|{"current"})


def choice(projected,allowed,now=20):
    auth=Authority(SCOPE,allowed,frozenset({"prepare_draft","check_info"}),frozenset({GOAL}),100)
    offers=(Affordance(GOAL,"check_info",(("key","new-check"),),"effect",.5),
            Affordance(GOAL,"prepare_draft",(("key","new-draft"),("text","new text")),"effect",1.))
    return select_action(offers,projected.action_feedback,authority=auth,goal=GOAL,context=CTX,
                         evidence_refs=("current",),allowed_feedback_refs=allowed,now=now,
                         utility_verified=True)


def project(j,c,b,a,now=20,**k):
    return project_feedback(j,c,b,scope=SCOPE,allowed_refs=a,now=now,**k)


class FeedbackBridgeTests(unittest.TestCase):
    def test_tool_success_only_no_votes(self):
        j,c,b,a=history()
        got=project(j,c,(),a)
        self.assertEqual(len(j),12)
        self.assertTrue(all(x.kind=="succeeded" for x in j if x.kind!="accepted"))
        self.assertFalse(got.action_feedback)
        self.assertFalse(got.utility_feedback)
        self.assertEqual(choice(got,a).status,"wait")

    def test_actual_verified_feedback_updates_both_selectors(self):
        j,c,b,a=history()
        got=project(j,c,b,a)
        self.assertEqual(len(got.action_feedback),6)
        self.assertEqual(len(got.utility_feedback),6)
        self.assertEqual([r.beneficial for r in got.action_feedback],[True]*3+[False]*3)
        self.assertEqual(choice(got,a).index,1)
        self.assertTrue(all(set(deps)<=a for _,deps in got.dependencies))
        # Utility learns from same independently positive benefits (not failed
        # or unhelpful records pooled under the same context).
        positive=project(j,c,b[:3],a)
        case=Case(SCOPE,CTX,GOAL,("current",))
        finding=Finding("obstacle",.9,("current",),"grounded")
        utility=assess(case,finding,train_feedback(positive.utility_feedback),allowed_refs=a)
        self.assertEqual(utility.action,"ask_candidate")
        mixed=assess(case,finding,train_feedback(got.utility_feedback),allowed_refs=a)
        self.assertEqual(mixed.action,"observe")

    def test_revocation_removes_positive_and_context_dependencies(self):
        j,c,b,a=history()
        for removed in ("benefit0","observed0","before0","ctx0",action_record_ref(j[0]),action_record_ref(j[1])):
            with self.subTest(removed=removed):
                allowed=a-{removed}
                new=project(j,c,b,allowed)
                self.assertNotIn("benefit0",{x.ref for x in new.action_feedback})
                self.assertEqual(choice(new,allowed).status,"wait")
                self.assertTrue(all(set(d)<=allowed for _,d in new.dependencies))

    def test_future_stale_unknown_rejected_without_negative_vote(self):
        j,c,b,a=history(3)
        future=replace(b[0],observed_at=20)
        stale=replace(b[1],valid_until=10)
        unknown=replace(b[2],outcome="unknown")
        got=project(j,c,(future,stale,unknown),a)
        self.assertEqual(len(got.action_feedback),1)
        self.assertIsNone(got.action_feedback[0].beneficial)
        self.assertIsNone(got.utility_feedback[0].beneficial)
        self.assertEqual(choice(got,a).status,"wait")
        self.assertFalse(project(j,c,b,a,max_age=1).action_feedback)

    def test_invalid_source_binding_and_self_verification(self):
        j,c,b,a=history()
        for bad in (replace(b[0],source="tool_success"),
                    replace(b[0],verified=False),replace(b[0],operation="ask_user"),
                    replace(b[0],signature="bad"),replace(b[0],observed_at=j[1].at),
                    replace(b[0],evidence_refs=(action_record_ref(j[1]),)),
                    replace(b[0],evidence_refs=c[0].evidence_refs)):
            with self.subTest(bad=bad):
                got=project(j,c,(bad,*b[1:]),a)
                self.assertNotIn(bad.ref,{r.ref for r in got.action_feedback})
                self.assertEqual(choice(got,a).status,"wait")
        late=replace(c[0],captured_at=j[0].at)
        self.assertEqual(choice(project(j,(late,*c[1:]),b,a),a).status,"wait")
        # A genuinely separate independently verified benefit source counts.
        independent=replace(b[0],source="independent_outcome")
        self.assertEqual(choice(project(j,c,(independent,*b[1:]),a),a).index,1)

    def test_duplicate_action_vote_and_conflicting_benefits(self):
        j,c,b,a=history(3)
        duplicate=replace(b[0],ref="duplicate",evidence_refs=("extra-proof",))
        allowed=a|{"duplicate","extra-proof"}
        got=project(j,(*c,*c),(*b,duplicate,*b),allowed)
        self.assertEqual(len(got.action_feedback),3)
        self.assertEqual(choice(got,allowed).index,1)
        conflicting=replace(duplicate,outcome="not_beneficial")
        got=project(j,c,(*b,conflicting),allowed)
        self.assertEqual(len(got.action_feedback),2)
        self.assertEqual(choice(got,allowed).status,"wait")
        inconsistent_same_ref=replace(b[0],outcome="not_beneficial")
        got=project(j,c,(*b,inconsistent_same_ref),a)
        self.assertEqual(len(got.action_feedback),2)
        self.assertEqual(choice(got,a).status,"wait")

    def test_explicit_decline_survives_context_withdrawal_age_and_positive_history(self):
        j,c,b,a=history(3)
        declined=replace(b[0],outcome="declined")
        # At a later age ordinary utility is stale; decline survives and no
        # revoked before-action content is used.
        got=project(j,c,(declined,*b[1:]),a-{"before0","ctx0"},now=50)
        self.assertEqual(got.declined_goals,frozenset({GOAL}))
        self.assertEqual(got.action_feedback[0].context,())
        self.assertTrue(got.action_feedback[0].declined)
        self.assertEqual(choice(got,a,50).reason,"prior_explicit_refusal")
        self.assertTrue(got.utility_feedback[0].declined)

        j=[]
        context,benefit,allowed=action(0,"ask_user",j,decline=True)
        got=project(j,(),(),frozenset(allowed|{"current"})-{"before0","ctx0"},now=50)
        self.assertTrue(got.action_feedback[0].declined)
        self.assertEqual(got.action_feedback[0].ref,action_record_ref(j[1]))
        self.assertEqual(got.declined_goals,frozenset({GOAL}))

    def test_existing_journal_integrity_and_replay(self):
        j,c,b,a=history(3)
        got=project(j,c,b,a)
        self.assertEqual(got,project(list(j),list(c),list(b),a))
        self.assertFalse(project([*j,j[-1]],c,b,a).action_feedback)
        self.assertFalse(project([j[1],j[0],*j[2:]],c,b,a).action_feedback)
        # accepted without terminal never supplies a benefit vote.
        missing=project(j[:-1],c,b,a)
        self.assertEqual(len(missing.action_feedback),2)


if __name__=="__main__":
    unittest.main()
