import asyncio,time
from unittest.mock import patch
from continuity_fixture import AsyncCase
from deep_fixture import HTTP,call,chat,profile
from pisces_h01 import budget
from pisces_h01.codec import millis
from pisces_h01.continuity import tools
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import Journal,replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads

class NativeRateGap(AsyncCase):
    def test_typed_read_yields_same_thread_at_known_provider_rate(self):
        origin=millis();tick=[origin];interval=60_000
        journal=Journal(self.control,clock=lambda:tick[0],monotonic=time.monotonic)
        async def run(j,t,g,p):
            mem=self.native.id/'memories';mem.mkdir(exist_ok=True)
            (mem/'rate_note.md').write_text('synthetic settled memory before rate boundary')
            wire=HTTP([chat(tools=[call('memory_read','rate_note',tag='rate_read')]),chat(finish='length')]);g.providers['deepseek']=DeepSeek(p.profile,wire)
            async with Host(g,self.native) as h:
                owner=Cognition(h);h.authorize=owner.authorize
                with patch.object(tools,'read',wraps=tools.read) as reader:
                    await owner.opportunity();first=await asyncio.wait_for(owner.foreground,40)
                    self.assertEqual(tick[0],origin)
                    self.assertEqual((first.thread,first.finish,first.code),(t,'yield',0))
                    self.assertEqual(first.errors,[]);self.assertEqual(len(first.units),1)
                    self.assertEqual((len(wire.calls),reader.call_count,budget.snapshot(self.control.directory)['calls_used']),(1,1,1));self.assertIsNone(wire.failure)
                    action,=j.items('action').values();self.assertEqual((action.data['state'],action.data['attempts'],action.data['effects']),('finished',1,[]))
                    await owner.finish();self.assertEqual(j.get('thread',t).data['state'],'runnable')
                    self.assertEqual(owner.status()['rest_ms'],0)
                    await owner.opportunity();self.assertIsNone(owner.foreground)
                    tick[0]+=interval-1;await owner.opportunity();self.assertIsNone(owner.foreground)
                    self.assertEqual((owner.started,len(wire.calls),len(j.items('unit'))),(1,1,1))
                    tick[0]+=1;await owner.opportunity();self.assertIsNotNone(owner.foreground)
                    second=await asyncio.wait_for(owner.foreground,40);await owner.finish()
                    self.assertEqual((second.thread,second.finish,second.code),(t,'output_limit',0));self.assertEqual(second.errors,[])
                    u1=j.get('unit',first.units[0]).data;u2=j.get('unit',second.units[0]).data
                    self.assertEqual(u1['session'],u2['session']);self.assertEqual(u2['reserved_at']-u1['reserved_at'],interval)
                    self.assertEqual((reader.call_count,len(wire.calls),owner.started,owner.ended,budget.snapshot(self.control.directory)['calls_used']),(1,2,2,2,2))
                    self.assertEqual(tuple(j.items('action').values()),(action,));self.assertFalse(g.ledger.pending() or g.controls.reason);self.assertIsNone(wire.failure)
                    self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,profile=profile(buffer_seconds=900,minimum_interval_ms=interval),scheduling=Scheduling(image_cognition=True,exploration=False),options={'workspace':True},duration=720_000,rounds=2,journal=journal,clock={'now':lambda:tick[0],'monotonic':time.monotonic})
