import asyncio
from threading import Event
from unittest.mock import patch
from continuity_fixture import AsyncCase,message
from deep_fixture import HTTP,call,chat,profile
from pisces_h01 import budget
from pisces_h01.codec import Rejected,canonical,key
from pisces_h01.continuity import tools
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity.journal import replay

class NativeDraft(AsyncCase):
    def exercise(self,stale):
        async def run(j,t,g,p):
            marker='B provisional conjecture: blue pear relation.'
            wire=HTTP([chat(tools=[call("memory_read","index",tag="native_park")]),chat(marker),chat(finish="length"),
                chat("I have set it aside for later review.") if stale=="after" else chat(finish="length")]
                +([chat(finish="length")] if stale=="after" else []));adapter=DeepSeek(p.profile,wire);g.providers['deepseek']=adapter
            release=Event();issued=asyncio.Event();loop=asyncio.get_running_loop();actual=tools.read
            def held(*a,**kw):
                loop.call_soon_threadsafe(issued.set)
                if not release.wait(55):raise AssertionError('park timeout')
                return actual(*a,**kw)
            (self.native.id/'memories').mkdir(exist_ok=True)
            async with Host(g,self.native) as h:
                owner=Cognition(h,parked_side=True,persist_parked_draft=True);h.authorize=owner.authorize
                with patch.object(tools,'read',side_effect=held) as read:
                    await owner.opportunity();a=owner.foreground
                    try:
                        await asyncio.wait_for(issued.wait(),35)
                        b=Threads(j).open('Independent B subject');before=Threads(j).get(b)
                        await g.inbox.receive(message(b,1,'fresh B evidence'));await g.inbox.project(owner.route)
                        rt=j.get('runtime',j.grant).ref
                        await owner.opportunity();side=await asyncio.wait_for(owner.side_task,35);self.assertFalse(side.usable)
                        u=j.get('unit',side.id,required=True);self.assertEqual(u.data['accounting'],'known')
                        await owner.finish_side()
                        draft=j.get('cursor',key('parked-read-draft',b),required=True)
                        self.assertEqual((draft.data['state'],draft.data['draft'],draft.data['unit'],draft.data['unit_ref']),('pending_unverified',marker,side.id,u.ref))
                        self.assertEqual(Threads(j).get(b),before);self.assertEqual(j.get('runtime',j.grant).ref,rt)
                        self.assertNotIn(u.data['session'],adapter.transcripts)
                        self.assertFalse(g.valid(u.data));self.assertEqual(len(j.items('service')),1)
                        with self.assertRaisesRegex(Rejected,'semantic_source'):Threads(j).revise(b,before[0].version,{'note':'unsafe'},unit=side.id)
                        action,=j.items('action').values()
                        with self.assertRaisesRegex(Rejected,'side_draft_no_effect'):await h.broker.propose(side.id,action.data['run'],'printf harmless')
                    finally:release.set()
                    first=await asyncio.wait_for(a,35);await owner.finish();self.assertEqual((first.thread,first.finish),(t,'output_limit'))
                    self.assertNotIn(marker,canonical(wire.calls[2]))
                    if stale is True:
                        await g.inbox.receive(message(b,1,'corrected B evidence',phase='edited',revision=2));await g.inbox.project(owner.route)
                    Threads(j).transition(t,j.get('thread',t).version,'dormant','fixture A completed')
                    await owner.opportunity();self.assertEqual(owner.current[0],b)
                    second=await asyncio.wait_for(owner.foreground,35);await owner.finish();self.assertEqual(second.thread,b)
                    if stale!="after":self.assertEqual(second.finish,"output_limit")
                    normal=j.get('unit',second.units[0]).data;parts=[p for p in normal['manifest']['included'] if p['kind']=='prior_side_draft'];body=canonical(wire.calls[3])
                    self.assertEqual(normal['receipt']['protocol']['input_kind'],'cold')
                    if stale is True:self.assertNotIn(marker,body);self.assertEqual(parts,[])
                    else:
                        self.assertIn('pending_unverified',body);self.assertIn('prior_side_draft',body);self.assertEqual(body.count(marker),1);self.assertEqual(len(parts),1);self.assertEqual(parts[0]['refs'],[draft.ref,u.ref])
                    self.assertEqual(j.get('cursor',key('parked-read-draft',b)).ref,draft.ref)
                    expected=(1,1,4,3,3,4)
                    if stale=="after":
                        self.assertEqual((normal["state"],normal["accounting"]),("completed","known"))
                        saved=adapter.transcripts[normal["session"]]
                        self.assertIn(marker,canonical(saved.messages))
                        self.assertEqual(Threads(j).get(b),before)
                        await g.inbox.receive(message(b,1,"corrected B evidence",phase="edited",revision=2));await g.inbox.project(owner.route)
                        await owner.opportunity();self.assertEqual(owner.current[0],b)
                        third=await asyncio.wait_for(owner.foreground,35);await owner.finish()
                        last=j.get("unit",third.units[0]).data
                        self.assertFalse(any(p["kind"]=="prior_side_draft" for p in last["manifest"]["included"]))
                        self.assertNotIn(marker,canonical(wire.calls[4]))
                        self.assertEqual(last["receipt"]["protocol"]["input_kind"],"cold")
                        expected=(1,1,5,4,4,5)
                    self.assertEqual((len(j.items('action')),read.call_count,len(wire.calls),owner.started,owner.ended,budget.snapshot(self.control.directory)['calls_used']),expected);self.assertFalse(g.ledger.pending());self.assertIsNone(wire.failure);self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,profile=profile(buffer_seconds=900),scheduling=Scheduling(exploration=False,broadcast=False),options={'workspace':True},duration=720000,rounds=4 if stale=="after" else 3)
    def test_known_draft_next_native_B_cold(self):self.exercise(False)
    def test_revised_source_withholds_draft(self):self.exercise(True)
    def test_source_revision_retires_seen_draft_prefix(self):self.exercise("after")
