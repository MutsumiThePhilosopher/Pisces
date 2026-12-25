"""Narrow signed H01 source -> C01/C03 -> offline C04 effect proof.

Temporary informed-test Journal and actual native Inbox; no Gateway, model
provider, production identity dispatch, account data or external messaging.
All goals/obstacle semantics and authority are explicitly fixture-authored.
"""
import asyncio
from dataclasses import replace

from support import Case
from pisces_h01.continuity.inbox import Dependencies, Inbox, Observation
from pisces_h01.continuity.journal import Journal, replay, uuid4
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads

from .contracts import Candidate, ConcernEvent, Opportunity
from .concerns import reduce
from .intervention import Authority, Effect, Fixture, GoalCheck, execute
from .native_projection import (SOURCE, BoundSample, TypedSample, encode_sample,
                                read_native_projection, select_with_native)

SUBJECT = "fixture-owner"
SCOPE = "care-effect"
OPERATIONS = frozenset({"prepare_draft", "ask_user"})


class NativeCareEffect(Case):
    settings = {"identity_scope": "informed_test"}

    def drive(self, run):
        async def local():
            journal = Journal(self.control, clock=self.clock, monotonic=lambda:self.clock()/1000)
            with journal.owner("care-effect-fixture", uuid4(), domain="synthetic"):
                thread = Threads(journal).open("Isolated evidence for care")
                inbox = Inbox(journal, Dependencies(journal), Scheduling())
                await run(journal, inbox, thread)
                # The C04 fixture must never produce a native action record.
                self.assertFalse(journal.items("action"))
                self.assertEqual(replay(self.control).checksum(), journal.checksum())
        asyncio.run(asyncio.wait_for(local(), timeout=90))

    async def ingest(self, j, inbox, thread, key, value, segment, *,
                     revision=1, phase="final", coverage="covered"):
        self.clock.advance(1)
        sample = TypedSample(SUBJECT,SCOPE,key,value)
        row = Observation(SOURCE, segment, revision, self.clock(),
                          encode_sample(sample), "synthetic", phase=phase,
                          coverage=coverage, threads=(thread,))
        await inbox.receive(row)
        return BoundSample(j.get("inbox",row.id,required=True).ref,sample)

    def read(self, thread, bindings, authority):
        return read_native_projection(self.control, bindings=bindings,
                    subject=SUBJECT,scope=SCOPE,thread=thread,now=self.clock(),
                    allowed_refs=authority.refs)

    def evidence_opportunity(self, snapshot, *, ident, goal_key, status_key):
        """Explicit fixture semantics only; not learned goal or C02 discovery."""
        known = {b.key:b for b in snapshot.beliefs if b.status=="known"}
        goal = known.get(goal_key)
        status = known.get(status_key)
        if goal is None or status is None or status.value!="pending":
            return None
        refs = (*goal.evidence_refs,*status.evidence_refs)
        return Opportunity(ident,SUBJECT,SCOPE,goal.value,refs,.8,.7,.9,.9,self.clock())

    def elect(self, thread, bindings, authority, opportunity, events):
        events.append(ConcernEvent(uuid4(),self.clock(),SCOPE,"observe",opportunity))
        native=self.read(thread,bindings,authority)
        current=reduce(events,SCOPE,self.clock(),native.allowed_refs)
        fresh,board=select_with_native(self.control, bindings=bindings,
                    subject=SUBJECT,scope=SCOPE,thread=thread,now=self.clock(),
                    allowed_refs=authority.refs,concerns=current,slots=1)
        self.assertEqual(fresh.allowed_refs,native.allowed_refs)
        selected=[c["id"] for g in board["broadcasts"] for c in g["cards"]]
        self.assertEqual(selected,["care:"+opportunity.id])
        events.append(ConcernEvent(uuid4(),self.clock(),SCOPE,"activate",
                                    target=opportunity.id))
        active=next(c for c in reduce(events,SCOPE,self.clock(),fresh.allowed_refs)
                    if c.id==opportunity.id)
        self.assertEqual(active.state,"active")
        return active

    def action(self, id, concern, op, args, cost):
        # Candidate.expected deliberately disagrees with independent fixture
        # readout; successful verification is not model self-assessment.
        return Candidate(id,concern.id,concern.scope,concern.goal,concern.refs,
                         op,args,"model claim deliberately unreliable",cost,self.clock()+200)

    def execute_current(self, thread, bindings, authority, candidate, concern, fixture,
                        journal, concern_events):
        """Deliberately re-read before effect; no atomicity across processes.

        The caller-provided earlier concern cannot itself authorize stale refs.
        Recompute current projection where possible. If withdrawn, pass the old
        concern only to demonstrate C04's own authority gate denies it; no
        fixture writes/results can follow denied current evidence.
        """
        live=self.read(thread,bindings,authority)
        narrowed=replace(authority, refs=authority.refs & live.allowed_refs)
        current={c.id:c for c in reduce(concern_events,SCOPE,self.clock(),live.allowed_refs)}
        actual=current.get(concern.id)
        if actual is None:
            # Testing the stale C04 gate is safe only when the live current
            # evidence grant provably denies that historical projection.
            self.assertFalse(set(concern.refs) <= narrowed.refs)
            actual=concern
        result=execute(candidate,actual,narrowed,fixture,journal,now=self.clock(),
                       utility_verified=True)  # fixed host test permission, not learned utility
        if result.charged>0:
            concern_events.append(ConcernEvent(uuid4(),self.clock(),SCOPE,"attempt",
                                               target=concern.id))
            outcome={"succeeded":"resolved","failed":"failed","unknown":"unknown",
                     "declined":"declined"}[result.state]
            concern_events.append(ConcernEvent(uuid4(),self.clock(),SCOPE,"feedback",
                                               target=concern.id,outcome=outcome))
        return result,live

    def test_withdrawal_between_board_and_effect_denies_then_fresh_election_and_readback(self):
        async def run(j,inbox,thread):
            goal=await self.ingest(j,inbox,thread,"goal","prepare_report","goal.1")
            status=await self.ingest(j,inbox,thread,"status","pending","status.1")
            bindings=[goal,status]
            authority=Authority(SCOPE,frozenset({goal.ref,status.ref}),OPERATIONS,
                                frozenset({"prepare_report"}),2.0)
            ce=[]; ae=[]
            fixture=Fixture(SCOPE,{},{"prepare_report":GoalCheck(
                                    "prepare_draft","report","isolated draft")})
            start=self.read(thread,bindings,authority)
            op=self.evidence_opportunity(start.snapshot,ident="c1",goal_key="goal",status_key="status")
            self.assertIsNotNone(op)
            old=self.elect(thread,bindings,authority,op,ce)
            stale=self.action("old-decision",old,"prepare_draft",
                           (("key","report"),("text","isolated draft")),1.0)
            # A signed actual inbox deletion arrives *after* native election
            # and before mock effect. Stale authority still lists prior ref;
            # only a fresh native check distinguishes it.
            deleted=await self.ingest(j,inbox,thread,"status","pending","status.1",
                                      revision=2,phase="deleted",coverage="missing")
            bindings.append(deleted)
            self.assertIn(status.ref,j.events)
            denied,live=self.execute_current(thread,bindings,authority,stale,old,
                                              fixture,ae,ce)
            self.assertNotIn(status.ref,live.allowed_refs)
            self.assertEqual(denied.state,"denied")
            self.assertEqual(denied.reason,"evidence_not_current")
            self.assertFalse(ae)
            self.assertFalse(fixture.effects)
            self.assertFalse(fixture.drafts)
            self.assertEqual(fixture.verify_calls,0)
            # Host records actual interruption, before any new attempt. A
            # replacement is independent source, not automatic permission.
            ce.append(ConcernEvent(uuid4(),self.clock(),SCOPE,"interrupt",target=old.id))
            fresh_status=await self.ingest(j,inbox,thread,"status","pending","status.fresh")
            bindings.append(fresh_status)
            unchanged=self.read(thread,bindings,authority)
            self.assertNotIn(fresh_status.ref,unchanged.allowed_refs)
            self.assertIsNone(self.evidence_opportunity(unchanged.snapshot,ident="c1",
                                                        goal_key="goal",status_key="status"))
            # Explicit owner grants the new signed source; no widening of
            # operation, goal or budget. New observation and selection needed.
            authority=replace(authority,refs=frozenset({goal.ref,fresh_status.ref}))
            ready=self.read(thread,bindings,authority)
            op2=self.evidence_opportunity(ready.snapshot,ident="c1",goal_key="goal",status_key="status")
            self.assertIsNotNone(op2)
            active=self.elect(thread,bindings,authority,op2,ce)
            self.assertNotEqual(active.refs,old.refs)
            stale_again,_=self.execute_current(thread,bindings,authority,stale,old,
                                                fixture,ae,ce)
            self.assertEqual(stale_again.state,"denied")
            self.assertFalse(ae)
            new=self.action("fresh-decision",active,"prepare_draft",
                          (("key","report"),("text","isolated draft")),1.0)
            success,_=self.execute_current(thread,bindings,authority,new,active,fixture,ae,ce)
            self.assertTrue(success.verified)
            self.assertEqual(success.state,"succeeded")
            self.assertEqual(fixture.drafts,{"report":"isolated draft"})
            self.assertEqual(fixture.effects,[Effect(new.id,"prepare_draft","report","isolated draft")])
            self.assertEqual([x.kind for x in ae],["accepted","succeeded"])
            self.assertEqual(fixture.verify_calls,1)
            self.assertEqual(reduce(ce,SCOPE,self.clock(),ready.allowed_refs)[0].state,"resolved")
            # After success, withdrawal blocks returning its stale status, but
            # the already recorded effect is not falsely "undone" by omission.
            withdrawn=await self.ingest(j,inbox,thread,"status","pending","status.fresh",
                                      revision=2,phase="deleted",coverage="missing")
            bindings.append(withdrawn)
            prior,_=self.execute_current(thread,bindings,authority,new,active,fixture,ae,ce)
            self.assertEqual(prior.state,"denied")
            self.assertEqual(prior.refs,())
            self.assertFalse(prior.verified)
            self.assertEqual(len(fixture.effects),1)
            self.assertEqual(len(ae),2)
        self.drive(run)

    def test_unknown_after_effect_is_local_and_authorized_mock_message_readback(self):
        async def run(j,inbox,thread):
            # Two independent explicit goals with different source coordinates.
            pairs=[]
            for suffix,goal in (("a","prepare_report"),("b","clarify_day")):
                pairs.append(await self.ingest(j,inbox,thread,"goal-"+suffix,goal,"goal."+suffix))
                pairs.append(await self.ingest(j,inbox,thread,"status-"+suffix,"pending","status."+suffix))
            authority=Authority(SCOPE,frozenset(p.ref for p in pairs),OPERATIONS,
                            frozenset({"prepare_report","clarify_day"}),4.0,
                            channels=frozenset({"synthetic_inbox"}),question_cap=2)
            ce=[]; ae=[]
            fixture=Fixture(SCOPE,{},{
                "prepare_report":GoalCheck("prepare_draft","report","local draft"),
                "clarify_day":GoalCheck("ask_user","day","Tuesday",question="Which day?"),
            },responses={"day":"Tuesday"},faults={"fault-action":"after"})
            start=self.read(thread,pairs,authority)
            a=self.elect(thread,pairs,authority,self.evidence_opportunity(start.snapshot,
                         ident="a",goal_key="goal-a",status_key="status-a"),ce)
            fault=self.action("fault-action",a,"prepare_draft",
                              (("key","report"),("text","local draft")),1.0)
            result,_=self.execute_current(thread,pairs,authority,fault,a,fixture,ae,ce)
            self.assertEqual(result.state,"unknown")
            self.assertFalse(result.verified)
            self.assertEqual(fixture.drafts,{"report":"local draft"})
            self.assertEqual(fixture.verify_calls,0)
            self.assertEqual([r.kind for r in ae],["accepted","unknown"])
            self.assertEqual(reduce(ce,SCOPE,self.clock(),start.allowed_refs)[0].state,"dormant")
            replayed,_=self.execute_current(thread,pairs,authority,fault,a,fixture,ae,ce)
            self.assertEqual((replayed.state,replayed.replayed),("unknown",True))
            again,_=self.execute_current(thread,pairs,authority,
                                         replace(fault,id="fault-retry"),a,fixture,ae,ce)
            self.assertEqual(again.state,"denied")
            self.assertEqual(len(fixture.effects),1)

            # Another authorized subject goal continues, with independent
            # native evidence, despite the ordinary error in the first.
            b=self.elect(thread,pairs,authority,self.evidence_opportunity(start.snapshot,
                         ident="b",goal_key="goal-b",status_key="status-b"),ce)
            question=self.action("ask-action",b,"ask_user",(("key","day"),("question","Which day?"),
                                              ("channel","synthetic_inbox")),0.5)
            success,_=self.execute_current(thread,pairs,authority,question,b,fixture,ae,ce)
            self.assertEqual((success.state,success.verified),("succeeded",True))
            self.assertEqual(fixture.verify_calls,1)
            self.assertEqual(len(fixture.messages),1)
            message=fixture.messages[0]
            self.assertEqual((message.channel,message.key,message.question,message.response),
                             ("synthetic_inbox","day","Which day?","Tuesday"))
            self.assertEqual([r.kind for r in ae],["accepted","unknown","accepted","succeeded"])
            self.assertEqual([c.state for c in reduce(ce,SCOPE,self.clock(),start.allowed_refs)],
                             ["dormant","resolved"])
        self.drive(run)


if __name__=="__main__":
    import unittest
    unittest.main()
