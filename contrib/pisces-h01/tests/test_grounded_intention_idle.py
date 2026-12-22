"""Actual synthetic Gateway and signed Job keep/commit; no external model."""
import asyncio
from unittest.mock import patch

from continuity_fixture import AsyncCase, invoke, message
from pisces_h01.codec import Rejected
from pisces_h01.continuity.actions import Broker, Job
from pisces_h01.continuity.journal import Journal, replay, uuid4
from pisces_h01.continuity.ledger import bound_receipt
from pisces_h01.continuity.threads import Threads
from test_background_recovery import seal
from test_common_intention import opts as common_opts
from test_workspace import continuity
from pisces_h01.continuity.scheduler import Scheduling


def opts():
    return dict(calls=10,receive=1024,
                scheduling=Scheduling(image_cognition=True,image_recall=False),
                options=dict(workspace=True,multi_reflections=True))


class GroundedIntent(AsyncCase):
    common = False

    async def keep(self,j,g,tid,delta,*,wrong_receipt=False):
        out=await g.submit(invoke(tid,preferred_backend="codex"))
        self.assertTrue(out.usable)
        u=j.get("unit",out.id).data
        b=Broker(g,self.native)
        job=Job(b,uuid4(),u,uuid4(),None)
        staged=await job.job_tool(dict(type="job",op="keep",data=delta))
        self.assertFalse(staged["committed"])
        receipt=await b.record(job.id,"finished",request=uuid4() if wrong_receipt else out.id,
                  thread=tid,rc=0,role=u["role"],grant=u["grant"],epoch=u["epoch"],revision=u["revision"])
        ref=Threads(j).revise(tid,u["revision"],job.delta,unit=out.id,receipts=[receipt])
        return ref,receipt

    def case_options(self):
        return {**(common_opts() if self.common else opts()),"calls":15,"duration":600000,
                "clock":dict(now=self.clock,monotonic=lambda:self.clock()/1000)}

    def journal(self):
        return Journal(self.control,clock=self.clock,monotonic=lambda:self.clock()/1000)

    def test_only_changed_receipt_bound_self_pause_competes_and_completed_does_not_replay(self):
        async def run(j,t,g,p):
            ts=Threads(j)
            ts.transition(t,1,"dormant","scheduler idle")
            manual=ts.open("Manual"); ts.revise(manual,1,dict(next_action="Manual plan",status="dormant",reason="manual"))
            scheduler=ts.open("Scheduler"); await self.keep(j,g,scheduler,dict(next_action="Saved while runnable"))
            ts.transition(scheduler,ts.get(scheduler)[0].version,"dormant","scheduler")
            page=ts.open("Page only"); await self.keep(j,g,page,dict(position="page 12",status="dormant",reason="paused"))
            same=ts.open("Unchanged",delta=dict(next_action="Same plan")); await self.keep(j,g,same,dict(next_action="Same plan",status="dormant",reason="paused"))
            wrong=ts.open("Wrong receipt"); await self.keep(j,g,wrong,dict(next_action="Wrong receipt",status="dormant",reason="paused"),wrong_receipt=True)
            with patch.object(j,"detail",wraps=j.detail) as detail:
                self.assertIsNone(g.image_cognition.idle_candidate())
                touched={c.args[0] for c in detail.call_args_list}
                self.assertFalse(touched.intersection(ts.get(x)[1].ref for x in (manual,scheduler,page)))
            target=ts.open("An explicit project")
            refs=await self.keep(j,g,target,dict(next_action="Compare the next experiment",status="dormant",reason="return later"))
            candidate=g.image_cognition.idle_candidate()
            self.assertIsNotNone(candidate)
            self.assertEqual(candidate[-1].thread,target)
            self.assertEqual(candidate[-1].refs,refs)
            self.assertEqual(candidate[-1].reason,"revisit_recorded_continuation")
            self.assertIsNone(g.image_cognition.idle())
            signal=message(manual,44,"A higher priority observation")
            await g.inbox.receive(signal)
            cap=1
            def collect(*_): return [],"normal",cap,8000,[],0
            with patch.object(g.compiler.workspace,"_collect",side_effect=collect):
                await g.compiler.workspace.update()
                self.assertIsNone(g.image_cognition.idle())
                self.assertEqual(ts.get(target)[0].data["state"],"dormant")
                cap=8
                await g.compiler.workspace.update()
                self.assertEqual(g.image_cognition.idle(),target)
                out=await g.submit(invoke(target,preferred_backend="codex"))
                self.assertTrue(out.usable)
                pkt,wire=p.calls[-1]
                self.assertEqual(pkt.manifest["background_plan"]["sources"],list(refs))
                cards=[c for c in continuity(wire)["image_workspace"] if c["kind"]=="reflect"]
                self.assertEqual(len(cards),1)
                self.assertEqual(cards[0]["body"]["reason"],"revisit_recorded_continuation")
                self.assertEqual(continuity(wire)["focus"]["next_action"],"Compare the next experiment")
                service=seal(j,target,"closed")
                g.image_cognition.settle_idle(target,j.get("service",service).ref,interrupted=False,modified=False,completed=True)
                if self.common:
                    self.assertEqual(g.image_cognition._idle_state()[2].history[-1].attempts,1)
                else:
                    history=g.image_cognition._idle_state()[2].history[-1]
                    self.assertEqual((history.attempts,history.useful,tuple(history.feedback)),(0,0,()))
                    self.assertGreater(history.until,self.clock()//1000)
                ts.transition(target,ts.get(target)[0].version,"dormant","scheduler again")
                self.clock.advance(121000)
                self.assertIsNone(g.image_cognition.idle_candidate())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,journal=self.journal(),**self.case_options())

    def test_exact_interrupted_deferred_source_resumes_once_and_keeps_cooldown(self):
        async def run(j,t,g,p):
            ts=Threads(j)
            refs=await self.keep(j,g,t,dict(continuations=["Continue comparison"],status="dormant",reason="pause"))
            with patch.object(g.compiler.workspace,"_collect",return_value=([],"normal",8,8000,[],0)):
                await g.compiler.workspace.update()
                self.assertEqual(g.image_cognition.idle(),t)
                async def cancelled(pkt,activity,prompt):
                    return bound_receipt(pkt,"cancelled",activity=uuid4(),usage=None)
                p.respond=cancelled
                out=await g.submit(invoke(t,preferred_backend="codex"))
                self.assertFalse(out.usable)
                s=seal(j,t,"closed")
                g.image_cognition.settle_idle(t,j.get("service",s).ref,interrupted=True,modified=False,completed=False)
                self.assertEqual(ts.get(t)[0].data["state"],"dormant")
                state=g.image_cognition._idle_state()[2]
                self.assertEqual(state.deferred[0].refs,refs)
                self.assertEqual(g.image_cognition.idle_candidate()[-1].kind,"resume")
                await g.compiler.workspace.update()
                self.assertEqual(g.image_cognition.idle(),t)
                p.respond=None
                out=await g.submit(invoke(t,preferred_backend="codex"))
                self.assertTrue(out.usable)
                s=seal(j,t,"closed")
                g.image_cognition.settle_idle(t,j.get("service",s).ref,interrupted=False,modified=False,completed=True)
                state=g.image_cognition._idle_state()[2]
                self.assertFalse(state.deferred)
                if self.common:
                    self.assertEqual(state.history[-1].attempts,1)
                else:
                    # With GWT feedback an unmeasured completion stays UNKNOWN.
                    self.assertEqual(state.history[-1].attempts,0)
                    self.assertGreater(state.history[-1].until,self.clock()//1000)
                ts.transition(t,ts.get(t)[0].version,"dormant","scheduler")
                self.assertIsNone(g.image_cognition.idle_candidate())
                ts.transition(t,ts.get(t)[0].version,"runnable","explicit new wake")
                await self.keep(j,g,t,dict(next_action="New explicit action",status="dormant",reason="pause"))
                self.assertIsNone(g.image_cognition.idle_candidate())
                self.clock.advance(121000)
                self.assertIsNotNone(g.image_cognition.idle_candidate())
        self.drive(run,journal=self.journal(),**self.case_options())

    def test_revision_revokes_active_plan_and_no_deferred_replay(self):
        self.revoke_plan()

    def test_numeric_thread_id_does_not_hide_plan_before_revocation(self):
        self.revoke_plan("cdefabcd-1234-4321-8987-eeeeffffeeee")

    def revoke_plan(self, tid=None):
        async def run(j,t,g,p):
            ts=Threads(j)
            if tid:
                t=ts.open("Synthetic plan",tid=tid)
            await self.keep(j,g,t,dict(next_action="Check the old plan",status="dormant",reason="pause"))
            with patch.object(g.compiler.workspace,"_collect",return_value=([],"normal",8,8000,[],0)):
                await g.compiler.workspace.update()
                self.assertEqual(g.image_cognition.idle(),t)
                async def replace(pkt,activity,prompt):
                    self.assertIn("background_plan",pkt.manifest)
                    ts.revise(t,ts.get(t)[0].version,dict(next_action=None))
                    return "Old plan reconsidered"
                p.respond=replace
                result=await g.submit(invoke(t,preferred_backend="codex"))
                self.assertFalse(result.usable)
                s=seal(j,t,"closed")
                g.image_cognition.settle_idle(t,j.get("service",s).ref,interrupted=True,modified=True,completed=False)
                self.assertFalse(g.image_cognition._idle_state()[2].deferred)
                ts.transition(t,ts.get(t)[0].version,"dormant","scheduler")
                self.assertIsNone(g.image_cognition.idle_candidate())
        self.drive(run,journal=self.journal(),**self.case_options())

    def test_owner_recovery_before_attempt_vs_role_stop(self):
        async def run():
            async with self.env(journal=self.journal(),**self.case_options()) as (j,target,g,p):
                await self.keep(j,g,target,dict(next_action="Continue a saved word",status="dormant",reason="pause"))
                with patch.object(g.compiler.workspace,"_collect",return_value=([],"normal",8,8000,[],0)):
                    await g.compiler.workspace.update()
                    self.assertEqual(g.image_cognition.idle(),target)
            async with self.env(journal=self.journal(),**self.case_options()) as (j,t,g,p):
                Threads(j).transition(t,1,"dormant","irrelevant")
                self.assertEqual(g.image_cognition.recover_idle(),"recovered")
                self.assertEqual(g.image_cognition.idle_candidate()[-1].kind,"resume")
                with patch.object(g.compiler.workspace,"_collect",return_value=([],"normal",8,8000,[],0)):
                    await g.compiler.workspace.update()
                    await g.control("stop",role="monolith")
                    self.assertIsNone(g.image_cognition.idle_candidate())
                    with self.assertRaisesRegex(Rejected,"not_permitted"):
                        g.image_cognition.idle()
                    self.assertFalse(p.calls)
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        asyncio.run(asyncio.wait_for(run(),90))

    def test_archive_and_external_lifecycle_replace_deferred_proof(self):
        async def run(j,t,g,p):
            ts=Threads(j)
            await self.keep(j,g,t,dict(next_action="Old completed work",status="dormant",reason="pause"))
            self.assertIsNotNone(g.image_cognition.idle_candidate())
            ts.transition(t,ts.get(t)[0].version,"archived","finished")
            self.assertIsNone(g.image_cognition.idle_candidate())
            target=ts.open("Independent continuation")
            refs=await self.keep(j,g,target,dict(next_action="Check the result",status="dormant",reason="pause"))
            with patch.object(g.compiler.workspace,"_collect",return_value=([],"normal",8,8000,[],0)):
                await g.compiler.workspace.update()
                self.assertEqual(g.image_cognition.idle(),target)
                async def cancelled(pkt,activity,prompt):
                    return bound_receipt(pkt,"cancelled",activity=uuid4(),usage=None)
                p.respond=cancelled
                self.assertFalse((await g.submit(invoke(target,preferred_backend="codex"))).usable)
                s=seal(j,target,"closed")
                g.image_cognition.settle_idle(target,j.get("service",s).ref,interrupted=True,modified=False,completed=False)
                self.assertEqual(g.image_cognition._idle_state()[2].deferred[0].refs,refs)
                self.assertEqual(g.image_cognition.idle_candidate()[-1].kind,"resume")
                ts.transition(target,ts.get(target)[0].version,"runnable","external wake")
                ts.transition(target,ts.get(target)[0].version,"dormant","external pause")
                self.assertIsNone(g.image_cognition.idle_candidate())
        self.drive(run,journal=self.journal(),**self.case_options())


class CommonGroundedIntent(GroundedIntent):
    common = True
