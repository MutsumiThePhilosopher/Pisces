"""Real signed rate-held lane; opportunity must decline without launch or ghost pin."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace
from continuity_fixture import AsyncCase,invoke
from pisces_h01.codec import millis
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import Journal,change,replay,uuid4
from pisces_h01.continuity.native import Slice
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.sessions import session_key
from pisces_h01.continuity.threads import Threads

class LaneWait(AsyncCase):
    def test_real_rate_held_lane_delays_fresh_owner_opportunity(self):
        origin=millis();tick=[origin];mono=[0.]
        journal=Journal(self.control,clock=lambda:tick[0],monotonic=lambda:mono[0])
        async def run(j,t,g,p):
            ts=Threads(j)
            first=await g.submit(invoke(t))
            self.assertTrue(first.usable)
            ts.transition(t,j.get("thread",t).version,"dormant","Finished first work")
            second=ts.open("Independent second question")
            launches=[]
            async def step(tid):
                launches.append((tid,tick[0]-origin))
                sid=uuid4()
                j.emit("focus.acquired",[change("service",sid,None,dict(owner=j.epoch,
                      state="active",segment=sid,thread=tid,role="monolith",at=j.clock()))])
                out=await g.submit(replace(invoke(tid),segment=sid))
                self.assertTrue(out.usable)
                row=j.get("service",sid)
                j.emit("focus.yielded",[change("service",sid,row,dict(row.data,state="closed",
                    run=None,code=0,units=[out.id],jobs=[],errors=[],reason="local_final"))],[row.ref])
                return Slice(sid,"monolith",tid,None,0,[out.id],[],[],"local_final")
            async def stop():pass
            h=SimpleNamespace(g=g,authorize=None,watcher=True,closed=False,launches={},
                wake=asyncio.Event(),step=step,broker=SimpleNamespace(running={},stop=stop))
            owner=Cognition(h)
            for advance in (0,250,750,999):
                tick[0]+=advance;mono[0]+=advance/1000
                self.assertIsNone(owner.stop_reason(),"temporarily blocked ordinary work must WAIT, not END")
                await owner.opportunity()
                if owner.foreground:
                    failure=await asyncio.gather(owner.foreground,return_exceptions=True)
                    print("EARLY LAUNCH",launches,"result",repr(failure),"provider calls",len(p.calls),"used",g.ledger.report()["used"],flush=True)
                    self.fail("known closed fresh lane authorized a premature native stretch")
                self.assertEqual((owner.started,owner.ended),(0,0))
                self.assertFalse(j.get("session",session_key(second,"monolith")))
                self.assertEqual(len(j.items("thread")),2)
                self.assertEqual(len(j.items("unit")),1)
            tick[0]+=1;mono[0]+=.001
            await owner.opportunity()
            self.assertIsNotNone(owner.foreground)
            await owner.foreground
            await owner.finish()
            print("RATE WAIT resumed",launches,"units",len(j.items("unit")),"provider calls",len(p.calls),"control",g.controls.reason,flush=True)
            self.assertEqual(launches,[(second,2000)])
            self.assertEqual((owner.started,owner.ended),(1,1))
            self.assertEqual(len(p.calls),2)
            self.assertFalse(g.ledger.pending() or g.controls.reason)
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        profile=Backend("codex","gpt-offline-terra","codex_ephemeral",9,("synthetic",),minimum_interval_ms=2000,max_output=1024)
        self.drive(run,profile=profile,calls=9,rounds=2,receive=1024,options=dict(workspace=True),
            scheduling=Scheduling(image_cognition=True,exploration=True,projection_ms=250),
            journal=journal,clock=dict(now=lambda:tick[0],monotonic=lambda:mono[0]))
