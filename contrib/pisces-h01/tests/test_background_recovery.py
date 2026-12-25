import asyncio
from dataclasses import replace
from types import SimpleNamespace

from continuity_fixture import AsyncCase, invoke, message
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import Journal, change, replay, uuid4
from pisces_h01.continuity.ledger import bound_receipt
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


def setup(j,t):
    ts=Threads(j)
    a=ts.open("Tide log A",delta={"note":"First tide observation."})
    b=ts.open("Tide log B",delta={"note":"Second tide observation."})
    refs=[ts.get(i)[1].ref for i in (a,b)]
    ts.revise(t,1,{"impression":dict(cue="tide",statement="The next tide sample is pending.",
        assessment="tentative",supports=refs,challenges=[])},impression_refs=refs)
    for tid in (a,b,t):
        ts.transition(tid,ts.get(tid)[0].version,"dormant","quiet")
    return a,b


def seal(j,tid,state):
    sid=uuid4()
    j.emit("runtime.clock",[change("service",sid,None,
           dict(owner=j.epoch,thread=tid,state=state))],[Threads(j).get(tid)[1].ref])
    return sid


class BackgroundRecovery(AsyncCase):
    def restart(self, mode):
        async def run():
            cfg=dict(calls=6,rounds=3,scheduling=Scheduling(image_cognition=True),
                     options=dict(workspace=True))
            async with self.env(journal=Journal(self.control,clock=self.clock),**cfg) as (j,thread,g,p):
                a,_=setup(j,thread)
                first_epoch=j.epoch
                self.assertEqual(g.image_cognition.idle(),thread)
                if mode=="closed":
                    # Stop after the service ledger is durable, before the
                    # normal settle_idle call would clear the proposal.
                    service=seal(j,thread,"closed")
                    j.emit("runtime.clock",[change("queue",thread,None,dict(through=service,
                           finish="local_final",attempted=1))],[j.get("service",service).ref])
                elif mode=="superseded":
                    ts=Threads(j)
                    ts.revise(a,ts.get(a)[0].version,{"note":"First finding withdrawn."})
                self.assertTrue(g.image_cognition._idle_state()[1]["active"])
            if mode=="expired":
                self.clock.advance(120_001)
            async with self.env(journal=Journal(self.control,clock=self.clock),**cfg) as (j,t,g,p):
                Threads(j).transition(t,1,"dormant","unrelated task")
                self.assertGreater(j.epoch,first_epoch)
                visits=[]
                async def step(tid):
                    visits.append(tid)
                    return SimpleNamespace(id=seal(j,tid,"closed"),finish="local_final",units=[])
                host=SimpleNamespace(g=g,authorize=None,step=step,wake=asyncio.Event())
                cog=Cognition(host)
                await cog.opportunity()
                if mode=="before":
                    self.assertIsNotNone(cog.foreground)
                    await cog.foreground
                    active=g.image_cognition._idle_state()[1]["active"]
                    self.assertEqual(active["kind"],"resume")
                    await cog.finish()
                    self.assertEqual(visits,[thread])
                else:
                    self.assertIsNone(cog.foreground,(cog.current,thread,g.image_cognition._idle_state()[1],[(k,v.data["state"]) for k,v in j.items("thread").items()]))
                    self.assertEqual(visits,[])
                    self.assertFalse(g.image_cognition._idle_state()[1]["active"])
                self.assertEqual(g.image_cognition._idle_state()[2].deferred,())
                self.assertEqual(replay(self.control).checksum(),j.checksum())
                self.assertFalse(p.calls)
        asyncio.run(asyncio.wait_for(run(),75))

    def test_restart_before_first_attempt_resumes_once(self):
        self.restart("before")

    def test_restart_after_completed_service_does_not_repeat_background_work(self):
        self.restart("closed")

    def test_source_replacement_before_restart_drops_old_plan(self):
        self.restart("superseded")

    def test_expired_activation_does_not_replay_even_when_sources_still_current(self):
        self.restart("expired")

    def test_new_observation_preempts_only_current_background_request(self):
        async def run(j,t,g,p):
            setup(j,t)
            arrived=asyncio.Event()
            async def provider(pkt,activity,q):
                await arrived.wait()
                return bound_receipt(pkt,"cancelled",activity=uuid4(),usage=None)
            p.respond=provider
            results=[]
            async def step(tid):
                outcome=await g.submit(invoke(tid))
                results.append(outcome)
                return SimpleNamespace(id=seal(j,tid,"closed"),finish="stale",units=[outcome.id])
            host=SimpleNamespace(g=g,authorize=None,step=step,wake=asyncio.Event())
            cog=Cognition(host)
            await cog.opportunity()
            await asyncio.wait_for(p.started.wait(),10)
            unrelated=message(uuid4(),1,"Irrelevant elsewhere")
            await g.inbox.receive(unrelated)
            row=j.get("inbox",unrelated.id,required=True)
            await cog.route(unrelated.id,row)
            self.assertFalse(p.interrupts)
            retracted=message(t,3,"Unverified gauge report about the active task.")
            withdrawal=replace(retracted,revision=2,phase="deleted",coverage="missing",
                               content="The sender withdrew the report.")
            await g.inbox.ingest([retracted,withdrawal])
            while await g.inbox.project(cog.route):
                pass
            if p.interrupts:
                arrived.set()
                await cog.foreground
            self.assertFalse(p.interrupts)
            fresh=message(t,2,"A surge changes the near-term observation.")
            await g.inbox.receive(fresh)
            row=j.get("inbox",fresh.id,required=True)
            await cog.route(fresh.id,row)
            await cog.route(fresh.id,row)
            self.assertEqual(len(p.interrupts),1)
            arrived.set()
            await cog.foreground
            await cog.finish()
            self.assertFalse(results[0].usable)
            self.assertFalse(g.image_cognition._idle_state()[1]["active"])
            self.assertEqual([d.thread for d in g.image_cognition._idle_state()[2].deferred],[t])
            self.assertEqual(Threads(j).get(t)[0].data["state"],"runnable")
            self.assertTrue(any(k==fresh.id for k,_ in g.inbox.relevant(t)))
            self.assertFalse(j.items("action"))
        self.drive(run,calls=8,rounds=3,scheduling=Scheduling(image_cognition=True),
                   options=dict(workspace=True))

    def test_source_revised_inflight_blocks_use_and_cannot_be_deferred(self):
        async def run(j,t,g,p):
            source,_=setup(j,t)
            self.assertEqual(g.image_cognition.idle(),t)
            async def replace_input(pkt,*_):
                self.assertIn("background_plan",pkt.manifest)
                ts=Threads(j)
                ts.revise(source,ts.get(source)[0].version,{"note":"The first observation was withdrawn."})
                return "Continue the old plan."
            p.respond=replace_input
            out=await g.submit(invoke(t))
            self.assertEqual(out.state,"completed")
            self.assertFalse(out.usable)
            s=seal(j,t,"closed")
            g.image_cognition.settle_idle(t,j.get("service",s).ref,interrupted=True,
                                         modified=False,completed=False)
            self.assertFalse(g.image_cognition._idle_state()[1]["active"])
            self.assertFalse(g.image_cognition._idle_state()[2].deferred)
            self.assertFalse(j.items("action"))
        self.drive(run,calls=6,scheduling=Scheduling(image_cognition=True),
                   options=dict(workspace=True))

    def test_native_host_reports_preemption_as_yield_without_launching_shell(self):
        from pisces_h01.continuity.native import Host

        async def run(j,t,g,p):
            setup(j,t)
            released=asyncio.Event()
            async def provider(pkt,activity,q):
                await released.wait()
                return bound_receipt(pkt,"cancelled",activity=uuid4(),usage=None)
            p.respond=provider
            async with Host(g,self.native) as host:
                cog=Cognition(host)
                host.authorize=cog.authorize
                await cog.opportunity()
                await asyncio.wait_for(p.started.wait(),15)
                fresh=message(t,3,"An unexpected fresh reading interrupts reflection.")
                await g.inbox.receive(fresh)
                await cog.route(fresh.id,j.get("inbox",fresh.id,required=True))
                released.set()
                stretch=await cog.foreground
                self.assertEqual(stretch.finish,"yield",stretch)
                self.assertFalse(stretch.jobs)
                self.assertEqual(len(p.interrupts),1)
                await cog.finish()
                self.assertIsNone(cog.done)
                self.assertEqual([d.thread for d in g.image_cognition._idle_state()[2].deferred],[t])
        self.drive(run,calls=6,rounds=3,scheduling=Scheduling(image_cognition=True),
                   options=dict(workspace=True))
