"""Actual signed rate-limited fresh session must WAIT before native launch."""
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
from pisces_h01.continuity.threads import Threads

class LaneWait(AsyncCase):
    def test_fresh_rate_limited_thread_waits_without_launch_or_new_thread(self):
        origin=millis();tick=[origin];mono=[0.]
        journal=Journal(self.control,clock=lambda:tick[0],monotonic=lambda:mono[0])
        async def run(j,t,g,p):
            ts=Threads(j)
            second=ts.open("Independent second question")
            launches=[];pauses=[];ids={t,second}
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
                ts.transition(tid,j.get("thread",tid).version,"dormant","Finished this independent work")
                return Slice(sid,"monolith",tid,None,0,[out.id],[],[],"local_final")
            async def stop():pass
            h=SimpleNamespace(g=g,authorize=None,watcher=True,closed=False,launches={},
                wake=asyncio.Event(),step=step,broker=SimpleNamespace(running={},stop=stop))
            async def wait(seconds):
                self.assertEqual(len(j.items("unit")),len(launches),"no rejected/ghost unit while waiting")
                self.assertEqual(set(j.items("thread")),ids,"no manufactured exploration while blocked")
                pauses.append(seconds);advance=max(1,round(seconds*1000));tick[0]+=advance;mono[0]+=advance/1000
                await asyncio.sleep(0)
            owner=Cognition(h,wait=wait)
            report=await asyncio.wait_for(owner.run(),60)
            print("RATE WAIT",report["phase"],"launches",launches,"waits",pauses,"units",len(j.items("unit")),"control",g.controls.reason,flush=True)
            self.assertEqual(report["phase"],"rounds")
            self.assertEqual((report["started"],report["ended"]),(2,2))
            self.assertEqual(set(t for t,_ in launches),ids)
            self.assertGreaterEqual(launches[1][1]-launches[0][1],2000)
            self.assertLessEqual(launches[1][1]-launches[0][1],2250)
            self.assertEqual(len(p.calls),2)
            self.assertFalse(g.ledger.pending() or g.controls.reason)
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        profile=Backend("codex","gpt-offline-terra","codex_ephemeral",9,("synthetic",),minimum_interval_ms=2000,max_output=1024)
        self.drive(run,profile=profile,calls=9,rounds=2,receive=1024,options=dict(workspace=True),
            scheduling=Scheduling(image_cognition=True,exploration=True,projection_ms=250),
            journal=journal,clock=dict(now=lambda:tick[0],monotonic=lambda:mono[0]))
