import unittest
from dataclasses import replace
from .contracts import ConcernEvent,Opportunity,Candidate
from .goal_settlement import GoalReceipt,project,elect,active_for_effect
from .intervention import Authority,Fixture,GoalCheck,execute

S="synthetic"
P="fixture-owner"
G="prepare-report"

def opp(refs=("goal","task"),at=1,ident="c1"):
    return Opportunity(ident,P,S,G,refs,.9,.8,.9,.9,at)

def observe(o=None,ref="obs"):
    o=o or opp()
    return ConcernEvent(ref,o.observed_at,o.scope,"observe",o)

def receipt(status="completed",ref="done",at=3,source="owner",verified=True,
            supports=("done-evidence",),opportunity=None):
    return GoalReceipt(ref,at,S,P,G,source,status,verified,supports,opportunity)

def check(events,rs=(),allowed=None,now=20,admitted=None):
    if allowed is None:
        allowed={"goal","task","unrelated","done","done-evidence","new","new-evidence",
                 "decline","decline-evidence","uncertain","uncertain-evidence"}
    if admitted is None:admitted={r.ref for r in rs}
    return project(events,rs,scope=S,now=now,admitted_receipts=admitted,allowed_refs=allowed)

class GoalSettlementTest(unittest.TestCase):
    def test_missing_and_unrelated_not_completed(self):
        events=[observe(),observe(opp(("goal","unrelated"),at=4),"later")]
        s=check(events)
        self.assertEqual(s.statuses[0].state,"unknown")
        self.assertEqual(s.concerns[0].state,"open")
        self.assertEqual(elect(s,allowed_refs={"goal","unrelated"})["decisions"],{"care:c1":"selected"})

    def test_explicit_completion_not_generic_reactivation(self):
        events=[observe(),observe(opp(("goal","unrelated"),at=4),"later")]
        s=check(events,[receipt()])
        self.assertEqual(s.statuses[0].state,"completed")
        self.assertEqual(s.statuses[0].at,3)
        self.assertEqual(s.concerns[0].state,"resolved")
        self.assertFalse(elect(s,allowed_refs={"goal","unrelated"})["broadcasts"])
        self.assertEqual(check(events,[receipt()],now=1000).concerns,s.concerns)

    def test_withdrawn_report_unknown_and_no_effect(self):
        e=[observe()]
        done=receipt()
        self.assertEqual(check(e,[done]).concerns[0].state,"resolved")
        s=check(e,[done],allowed={"goal","task"})
        self.assertEqual(s.statuses[0].state,"unknown")
        self.assertEqual(s.concerns[0].state,"open")
        self.assertFalse(s.eligible)
        self.assertFalse(elect(s,allowed_refs={"goal","task"})["broadcasts"])

    def test_explicit_reopen_fresh_current_evidence(self):
        done=receipt()
        fresh=receipt("reopened","new",5,supports=("new-evidence",),
                      opportunity=opp(("goal","new","new-evidence"),at=5,ident="new-alias"))
        s=check([observe()],[done,fresh])
        self.assertEqual(s.statuses[0].state,"reopened")
        self.assertEqual(s.concerns[0].state,"open")
        self.assertEqual(s.concerns[0].id,"c1")
        self.assertEqual(elect(s,allowed_refs={"goal","new","new-evidence"})["decisions"],
                         {"care:c1":"selected"})
        withdrawn=check([observe()],[done,fresh],allowed={"goal","task","done","done-evidence"})
        self.assertEqual(withdrawn.statuses[0].state,"unknown")
        self.assertFalse(withdrawn.eligible)

    def test_old_reopen_cannot_authorize_later_unrelated_observation(self):
        fresh=receipt("reopened","new",5,supports=("new-evidence",),
                      opportunity=opp(("goal","new","new-evidence"),at=5))
        e=[observe(),observe(opp(("goal","unrelated"),at=8),"later")]
        s=check(e,[receipt(),fresh])
        self.assertEqual(s.statuses[0].state,"unknown")
        self.assertFalse(s.eligible)

    def test_refusal_durable_and_reopen_not_authorization(self):
        reject=receipt("refused","decline",3,supports=("decline-evidence",))
        fresh=receipt("reopened","new",5,supports=("new-evidence",),
                      opportunity=opp(("goal","new","new-evidence"),at=5))
        later=observe(opp(("goal","unrelated"),at=7),"later")
        s=check([observe(),later],[reject,fresh],
                allowed={"goal","task","unrelated","new","new-evidence"})
        self.assertEqual(s.concerns[0].state,"closed")
        self.assertEqual(s.statuses[0].state,"refused")
        self.assertFalse(s.eligible)

    def test_separate_native_owner_authorization_then_fresh_reopen(self):
        reject=receipt("refused","decline",3,supports=("decline-evidence",))
        fresh=receipt("reopened","new",5,supports=("new-evidence",),
                      opportunity=opp(("goal","new","new-evidence"),at=5))
        authorized=ConcernEvent("explicit-owner-authorize",4,S,"authorize",target="c1")
        s=check([observe(),authorized],[reject,fresh])
        self.assertEqual(s.concerns[0].state,"open")
        self.assertEqual(s.statuses[0].state,"reopened")
        self.assertTrue(s.eligible)

    def test_unverified_and_nonadmitted_do_not_make_completion(self):
        for r,admitted in ((receipt(verified=False),None),(receipt(),set())):
            s=check([observe()],[r],admitted=admitted)
            self.assertEqual(s.statuses[0].state,"unknown")
            self.assertNotEqual(s.concerns[0].state,"resolved")
        self.assertTrue(check([observe()],[receipt()],admitted=set()).eligible)

    def test_foreign_receipt_and_missing_goal_denied(self):
        for r in (replace(receipt(),scope="other"),replace(receipt(),subject="other"),
                  replace(receipt(),goal="other")):
            s=check([observe()],[r])
            self.assertEqual(s.statuses[0].state,"unknown")
            self.assertEqual(s.concerns[0].state,"open")
        self.assertEqual(check([],[receipt()]).concerns,())

    def test_asof_and_uncertain_recent_supersedes(self):
        earlier=check([observe()],[receipt()],now=2)
        self.assertEqual(earlier.statuses[0].state,"unknown")
        uncertain=receipt("unknown","uncertain",5,supports=("uncertain-evidence",))
        latest=check([observe()],[receipt(),uncertain])
        self.assertEqual(latest.statuses[0].state,"unknown")
        self.assertFalse(latest.eligible)

    def test_pending_attempt_not_faked_settled(self):
        e=[observe(),ConcernEvent("activate",2,S,"activate",target="c1"),
           ConcernEvent("attempt",3,S,"attempt",target="c1")]
        s=check(e,[receipt(at=4)])
        self.assertEqual(s.concerns[0].attempts,1)
        self.assertNotEqual(s.concerns[0].state,"resolved")
        self.assertIsNone(active_for_effect(s,"c1"))

    def test_duplicate_and_conflicting_receipt(self):
        r=receipt()
        self.assertEqual(check([observe()],[r]),check([observe()],[r,r]))
        with self.assertRaises(ValueError):
            check([observe()],[r,replace(r,verified=False)])
        with self.assertRaises(ValueError):
            check([observe()],[r,replace(r,ref="new")])

    def test_reopen_requires_distinct_new_evidence_and_owner(self):
        r=receipt("reopened","new",5,supports=("done-evidence",),
                  opportunity=opp(("goal","new","done-evidence"),at=5))
        s=check([observe()],[receipt(),r])
        self.assertEqual(s.statuses[0].state,"unknown")
        self.assertFalse(s.eligible)
        with self.assertRaises(ValueError):
            check([observe()],[receipt(),replace(r,source="independent_outcome")])

    def test_actual_effect_and_independent_receipt_prevent_duplicate(self):
        events=[observe(),ConcernEvent("activate",2,S,"activate",target="c1")]
        c=active_for_effect(check(events),"c1")
        self.assertIsNotNone(c)
        authority=Authority(S,frozenset(c.refs),frozenset({"prepare_draft"}),frozenset({G}),2)
        fixture=Fixture(S,{}, {G:GoalCheck("prepare_draft","draft1","safe draft")})
        log=[]
        cand=Candidate("a1",c.id,S,G,c.refs,"prepare_draft",
                       (("key","draft1"),("text","safe draft")),"model guess",1,10)
        outcome=execute(cand,c,authority,fixture,log,now=2,utility_verified=True)
        self.assertEqual(outcome.state,"succeeded")
        self.assertTrue(outcome.verified)
        self.assertEqual(fixture.drafts["draft1"],"safe draft")
        # Only independently verified actual readback is admitted as a receipt;
        # host fixture grants it, not model self-reported expected field.
        done=receipt(source="independent_outcome")
        s=check(events,[done])
        self.assertIsNone(active_for_effect(s,"c1"))
        # Current closure or subsequent withdrawal cannot mint another action.
        self.assertFalse(check(events,[done],allowed={"goal","task"}).eligible)
        self.assertEqual(len(fixture.effects),1)
        self.assertEqual(len(log),2)
        # An arbitrary model completion claim without host receipt grant cannot
        # close. No new actual action is taken; native C04 ledger still gates.
        noauth=check(events,[done],admitted=set())
        self.assertEqual(noauth.statuses[0].state,"unknown")
