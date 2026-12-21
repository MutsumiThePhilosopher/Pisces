"""Exact role revocations can't keep an otherwise idle period waiting to expiration."""
import asyncio
from types import SimpleNamespace
from continuity_fixture import AsyncCase
from test_role_stop_admission import MailHarness
from pisces_h01.codec import millis
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import replay

class NoLane(AsyncCase):
    def test_both_genuinely_stopped_roles_end_without_polling(self):
        tick=[millis()]
        elapsed=[0.]
        async def run(j,t,g,p):
            async def step(tid):raise AssertionError("stopped launch")
            async def stop():pass
            h=SimpleNamespace(g=g,authorize=None,watcher=True,closed=False,launches={},
                wake=asyncio.Event(),step=step,broker=SimpleNamespace(running={},stop=stop))
            dm=MailHarness(h,t);pauses=[]
            async def wait(seconds):
                pauses.append(seconds);elapsed[0]+=seconds;tick[0]+=max(1,round(seconds*1000))
                await asyncio.sleep(0)
            owner=Cognition(h,direct=dm,wait=wait)
            await g.control("stop","monolith")
            await g.control("stop","responder")
            self.assertTrue(g.controls.scoped_stopped("monolith") and g.controls.scoped_stopped("responder"))
            result=await asyncio.wait_for(owner.run(),10)
            print("both scoped",result["phase"],"virtual seconds",sum(pauses),"waits",len(pauses),
                "units",len(j.items("unit")),"tasks",len(p.calls),"pending",g.ledger.pending(),flush=True)
            self.assertFalse(g.controls.reason or g.ledger.pending() or p.calls or j.items("unit"))
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            self.assertEqual(result["phase"],"monolith_stopped")
            self.assertEqual(pauses,[])
        self.drive(run,paired_dm=True,options=dict(workspace=True),duration=120000,rounds=1,
            clock=dict(now=lambda:tick[0],monotonic=lambda:elapsed[0]))

    def test_both_stopped_do_not_discard_held_local_lane(self):
        async def run(j,t,g,p):
            h=SimpleNamespace(g=g,authorize=None,watcher=True,closed=False,launches={},
                wake=asyncio.Event(),broker=SimpleNamespace(running={}))
            dm=MailHarness(h,t);owner=Cognition(h,direct=dm)
            await g.control("stop","monolith")
            await g.control("stop","responder")
            # A held lane is distinct from unclaimed mail and still must drain.
            dm.pending_dm=True
            self.assertIsNone(owner.stop_reason())
            dm.pending_dm=False;dm.outbound.working=t
            self.assertIsNone(owner.stop_reason())
            dm.outbound.working=None
            async with dm.acting:
                self.assertIsNone(owner.stop_reason())
            self.assertEqual(owner.stop_reason(),"monolith_stopped")
            self.assertFalse(p.calls or j.items("unit") or g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,paired_dm=True,options=dict(workspace=True),duration=120000,rounds=1)
