"""Actual native Host entry with synthetic wire; no real providers."""
import asyncio
from threading import Event
from dataclasses import replace
from pisces_h01 import budget
from pisces_h01.continuity.journal import uuid4
from unittest.mock import patch
from continuity_fixture import AsyncCase,message
from deep_fixture import HTTP,call,chat,profile
from pisces_h01.codec import Rejected,canonical
from pisces_h01.continuity import tools
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity.journal import replay

class NativeParkedOptin(AsyncCase):
    def test_native_A_B_A_without_host_step_replacement(self):
        async def run(j,t,g,p):
            captured=[]
            async def responses(calls):
                original=g.active.packet
                if len(calls)==1:
                    fake=replace(original,manifest=dict(original.manifest,side_draft={"borrower_segment":uuid4()}))
                    with self.assertRaisesRegex(Rejected,"side_binding"):
                        await h.before(fake)
                    self.assertEqual(budget.snapshot(self.control.directory)["calls_used"],1)
                    return chat(tools=[call("memory_read","index",tag="native_park")])
                if len(calls)==2:
                    captured.append(original)
                    fake=replace(original,manifest=dict(original.manifest,side_draft=dict(original.manifest["side_draft"],borrower_segment=uuid4())))
                    for forged in (fake,replace(original)):
                        with self.assertRaisesRegex(Rejected,"side_binding"):
                            await h.before(forged)
                    self.assertEqual(budget.snapshot(self.control.directory)["calls_used"],2)
                    return chat("B inert draft")
                return chat(finish="length")
            wire=HTTP(responses)
            g.providers['deepseek']=DeepSeek(p.profile,wire)
            release=Event();issued=asyncio.Event();loop=asyncio.get_running_loop();actual=tools.read
            def held(*a,**kw):
                loop.call_soon_threadsafe(issued.set)
                if not release.wait(55): raise AssertionError('park read timeout')
                return actual(*a,**kw)
            async with Host(g,self.native) as h:
                owner=Cognition(h,parked_side=True);h.authorize=owner.authorize
                with patch.object(tools,'read',side_effect=held) as read:
                    await owner.opportunity();a=owner.foreground
                    try:
                        await asyncio.wait_for(issued.wait(),35)
                        self.assertFalse(a.done() or g.active or g.admitting or g.queue or g.ledger.pending())
                        action,=j.items('action').values(); self.assertEqual(action.data['state'],'running')
                        b=Threads(j).open('independent second subject')
                        incoming=await g.inbox.receive(message(b,1,'fresh B evidence'))
                        await g.inbox.project(owner.route)
                        rt=j.get('runtime',j.grant).ref
                        with self.assertRaisesRegex(Rejected,'no_autonomous_lease'): owner.authorize(b,'monolith')
                        await owner.opportunity();self.assertIs(owner.foreground,a);self.assertIsNotNone(owner.side_task)
                        side=await asyncio.wait_for(owner.side_task,35);self.assertFalse(side.usable)
                        row=j.get('unit',side.id,required=True).data
                        self.assertEqual((row['thread'],row['accounting']),(b,'known'))
                        self.assertEqual(len(wire.calls),2);self.assertNotIn('tools',wire.calls[1]);self.assertIn('fresh B evidence',canonical(wire.calls[1]))
                        self.assertEqual(j.get('runtime',j.grant).ref,rt);self.assertEqual(j.get('action',action.data['id']).ref,action.ref)
                        await owner.finish_side()
                        self.assertEqual(len(captured),1)
                        with self.assertRaisesRegex(Rejected,"side_binding"):
                            await h.before(captured[0])
                        self.assertEqual(budget.snapshot(self.control.directory)["calls_used"],2)
                        await owner.opportunity();self.assertIsNone(owner.side_task)
                    finally: release.set()
                    result=await asyncio.wait_for(a,20);await owner.finish()
                    self.assertEqual((result.thread,result.finish),(t,'output_limit'))
                    final,=j.items('action').values();self.assertEqual((final.data['state'],final.data['attempts'],final.data['effects']),('finished',1,[]))
                    self.assertEqual((read.call_count,len(wire.calls),owner.started,owner.ended),(1,3,2,2));self.assertFalse(g.ledger.pending())
                    self.assertEqual(budget.snapshot(self.control.directory)["calls_used"],3)
                    self.assertIsNone(wire.failure)
                    self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,profile=profile(buffer_seconds=900),scheduling=Scheduling(exploration=False),options={'workspace':True},duration=720000,rounds=2)

    def test_native_mirror_race_ends_park_before_side_dispatch(self):
        async def run(j,t,g,p):
            wire=HTTP([chat(tools=[call("memory_read","index",tag="native_park")]),chat(finish="length")])
            g.providers["deepseek"]=DeepSeek(p.profile,wire)
            release=Event()
            mirror_release=Event()
            issued=asyncio.Event()
            mirrored=asyncio.Event()
            loop=asyncio.get_running_loop()
            actual=tools.read
            actual_reserve=budget.reserve_packet
            def held(*a,**kw):
                loop.call_soon_threadsafe(issued.set)
                if not release.wait(55):
                    raise AssertionError("park read timeout")
                return actual(*a,**kw)
            def reserve(directory,controls,packet):
                result=actual_reserve(directory,controls,packet)
                if packet.manifest.get("side_draft") is not None:
                    loop.call_soon_threadsafe(mirrored.set)
                    if not mirror_release.wait(55):
                        raise AssertionError("mirror wait timeout")
                return result
            async with Host(g,self.native) as h:
                owner=Cognition(h,parked_side=True);h.authorize=owner.authorize
                with patch.object(tools,"read",side_effect=held) as read, patch.object(budget,"reserve_packet",side_effect=reserve):
                    await owner.opportunity();a=owner.foreground
                    try:
                        await asyncio.wait_for(issued.wait(),35)
                        b=Threads(j).open("independent second subject")
                        await g.inbox.receive(message(b,1,"fresh B evidence"))
                        await g.inbox.project(owner.route)
                        await owner.opportunity()
                        side_task=owner.side_task
                        self.assertIsNotNone(side_task)
                        await asyncio.wait_for(mirrored.wait(),35)
                        self.assertEqual(budget.snapshot(self.control.directory)["calls_used"],2)
                        self.assertEqual(len(wire.calls),1)
                        park,=h.read_parks.values()
                        release.set()
                        async def until_ended():
                            while park.physical.is_set():
                                await asyncio.sleep(.01)
                        await asyncio.wait_for(until_ended(),10)
                    finally:
                        release.set()
                        mirror_release.set()
                    side=await asyncio.wait_for(side_task,20)
                    self.assertFalse(side.usable)
                    row=j.get("unit",side.id,required=True).data
                    self.assertEqual(row["thread"],b)
                    self.assertNotEqual(row["accounting"],"withdrawn")
                    self.assertIsNone(row.get("presented"))
                    self.assertEqual(row["state"],"rejected")
                    await owner.finish_side()
                    result=await asyncio.wait_for(a,25);await owner.finish()
                    self.assertEqual(result.thread,t)
                    final,=j.items("action").values()
                    self.assertEqual((final.data["state"],final.data["attempts"],final.data["effects"]),("finished",1,[]))
                    self.assertEqual((read.call_count,len(wire.calls)),(1,2))
                    self.assertEqual(budget.snapshot(self.control.directory)["calls_used"],3)
                    self.assertFalse(g.ledger.pending())
                    self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,profile=profile(buffer_seconds=900),scheduling=Scheduling(exploration=False),options={"workspace":True},duration=720000,rounds=2)
