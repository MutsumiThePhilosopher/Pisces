"""Managed opportunities: same thread across rest, no automatic restart or prepaid retries."""
import asyncio
import secrets

from continuity_fixture import AsyncCase, message
from pisces_h01 import budget
from pisces_h01.codec import Rejected, canonical, millis
from pisces_h01.continuity.cognitiond import Cognition, shadow
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from test_managed_native import bash
from test_workspace import continuity


class Period(AsyncCase):
    def calendar(self):
        self.clock.t=millis()
        self.mono=lambda:self.clock()/1000
        self.j=Journal(self.control,clock=self.clock,monotonic=self.mono)
        return dict(clock={"now":self.clock,"monotonic":self.mono},journal=self.j,
                    options=dict(workspace=True),duration=960000,
                    scheduling=Scheduling(projection_ms=60000))

    def test_M01_M14_C13_same_thread_across_three_intervals(self):
        params=self.calendar()
        a,b=["v"+secrets.token_hex(7) for _ in range(2)]
        unanticipated=secrets.token_hex(7)
        async def test(j,t,g,p):
            arrivals=[]
            n=self.native
            async def mock(packet,active,q):
                if packet.envelope["role"]=="recap":
                    return canonical(dict(summary="Two alternatives remain.",themes=[],step_ids=[]))
                ctx=continuity(q)
                self.assertEqual(ctx["thread"],t)
                arrivals.append(ctx["orientation"]["observed_ms"])
                if len(arrivals)==1:
                    data=canonical(dict(page="5",open=[a,b]))
                    return bash("printf %s '"+data+"' | continuity keep\nFINAL='first'")
                material=ctx["focus"]["workset"]["material"]
                self.assertEqual(material["open"],[a,b])
                if len(arrivals)==2:
                    self.assertIn(unanticipated,canonical(ctx["deltas"]))
                    return bash("printf %s '"+material["open"][1]+"' > record\nFINAL='second'")
                self.assertEqual(material["note"],"second")
                return bash("printf %s '"+material["open"][0]+"' >> record\nFINAL='third'")
            p.respond=mock
            views=[]
            async def status(obj):
                views.append(obj)
            async with Host(g,n) as h:
                inserted=False
                async def wait(s):
                    nonlocal inserted
                    self.assertGreater(s,0)
                    if not inserted and len(arrivals)==1:
                        await g.inbox.receive(message(t,"correction",unanticipated))
                        inserted=True
                    self.clock.advance(max(1,round(s*1000)))
                    await asyncio.sleep(0)
                watcher=Cognition(h,notify=status,wait=wait)
                state=await asyncio.wait_for(watcher.run(),70)
                self.assertEqual((state["phase"],state["started"],state["ended"]),("rounds",3,3),state)
                self.assertEqual(len(arrivals),3)
                self.assertTrue(all(b-a>=300000 for a,b in zip(arrivals,arrivals[1:])))
                self.assertEqual((n.work/"record").read_text(),b+a)
                self.assertEqual(len(j.items("thread")),1)
                self.assertTrue(any(x["phase"]=="rest" and not x["computing"] for x in views))
                self.assertFalse((n.run/"monolith.wake_at").exists())
                with self.assertRaisesRegex(Rejected,"period_used"):
                    await watcher.run()
            self.assertTrue(budget.snapshot(self.control.directory)["paused"])
            self.assertFalse(n.running)
        self.drive(test,rounds=3,**params)
        prior=self.native.log.read_bytes()
        view=replay(self.control)
        report=shadow(self.control,now=self.clock())
        self.assertEqual(report["state"],view.checksum())
        self.assertEqual(report["compute"]+report["deliveries"]+report["mutations"],0)
        self.assertEqual(report["proposed"],next(iter(view.items("thread"))))
        self.assertEqual(prior,self.native.log.read_bytes())

    def test_M14_C08_C16_open_then_no_repeated_empty_renewal(self):
        params=self.calendar()
        async def mock(pkt,a,q):
            if pkt.envelope["role"]=="recap":
                return canonical(dict(summary="Quiet.",step_ids=[],themes=[]))
            self.assertIsNone(continuity(q)["focus"]["goal"])
            return bash("FINAL='quiet'")
        async def test(j,t,g,p):
            Threads(j).transition(t,1,"archived","no longer current")
            async def wait(s):
                self.clock.advance(max(1,round(s*1000)))
                await asyncio.sleep(0)
            async with Host(g,self.native) as h:
                state=await Cognition(h,wait=wait).run()
                self.assertEqual(state["exploratory"],1,state)
                self.assertEqual(state["phase"],"rounds",state)
                self.assertEqual(len(j.items("thread")),2)
                extra=next(r for k,r in j.items("thread").items() if k!=t)
                self.assertEqual(extra.data["state"],"dormant")
                self.assertEqual(extra.data["reason"],"repeated_material")
                self.assertEqual(j.get("queue",extra.data["id"]).data["repeat"],2)
        self.drive(test,respond=mock,rounds=3,**params)

    def test_M07_C13_drain_lets_inflight_finish_then_denies_followup(self):
        async def test(j,t,g,p):
            release=asyncio.Event()
            async def mock(*args):
                await release.wait()
                return bash("printf settled > first\ncat first")
            p.respond=mock
            async with Host(g,self.native) as h:
                runner=Cognition(h)
                task=asyncio.create_task(runner.run())
                await asyncio.wait_for(p.started.wait(),25)
                await g.drain()
                release.set()
                state=await asyncio.wait_for(task,30)
                self.assertEqual(state["phase"],"drain",state)
                self.assertFalse(g.ledger.pending())
                self.assertEqual((self.native.work/"first").read_text(),"settled")
                self.assertEqual(len(p.calls),1)
                self.assertEqual(len(j.items("action")),1)
                self.assertFalse(p.interrupts)
        self.drive(test,rounds=3,options=dict(workspace=True))

    def test_M07_C13_force_during_first_call_forbids_effect(self):
        async def test(j,t,g,p):
            run=asyncio.Event()
            async def answer(*args):
                await run.wait()
                return bash("printf rejected > forbidden\nFINAL='incorrect'")
            p.respond=answer
            async with Host(g,self.native) as h:
                owner=Cognition(h)
                task=asyncio.create_task(owner.run())
                await asyncio.wait_for(p.started.wait(),25)
                await g.control("force")
                run.set()
                state=await asyncio.wait_for(task,20)
                self.assertEqual(state["phase"],"force",state)
                self.assertFalse((self.native.work/"forbidden").exists())
                self.assertEqual(len(p.interrupts),1)
                self.assertFalse(j.items("action"))
        self.drive(test,options=dict(workspace=True))
