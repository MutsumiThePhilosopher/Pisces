"""New-grant zero rest is an actual owner-loop property, not a CLI slogan."""
import asyncio
from continuity_fixture import AsyncCase
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.scheduler import Scheduling
import test_scheduler_consolidation as fixture

class ZeroRest(AsyncCase):
    def test_two_actual_owner_stretches_no_rest_default(self):
        async def run(j,t,g,p):
            self.assertEqual(g.grant.rest_ms,0)
            h=fixture.Dynamic.host(self,g);views=[]
            async def notify(status):views.append(status)
            owner=Cognition(h,notify=notify)
            result=await asyncio.wait_for(owner.run(),20)
            self.assertEqual((result["phase"],result["started"],result["ended"]),("rounds",2,2))
            self.assertTrue(views)
            self.assertFalse(any(v["phase"]=="rest" or v["rest_ms"] for v in views))
            rows=[j.detail(ref)["changes"] for ref in j.order if j.events[ref]["kind"]=="runtime.clock"]
            settled=[c["data"] for x in rows for c in x if c["collection"]=="queue"]
            self.assertEqual(len(settled),2)
            self.assertTrue(all(x["rest_until"]>=x["at"] and x["rest_until"]-x["at"]<20 for x in settled))
            self.assertFalse(g.ledger.pending() or p.calls)
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            print("new grant actual slices",result["started"],"max displayed rest",max(v["rest_ms"] for v in views),"queue rest delta",[x["rest_until"]-x["at"] for x in settled],flush=True)
        self.drive(run,options=dict(workspace=True),rounds=2,
                   scheduling=Scheduling(exploration=False))
