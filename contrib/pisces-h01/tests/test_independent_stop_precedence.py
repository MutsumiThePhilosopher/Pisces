"""The actual signed global control during clean closure wins earlier local end."""
import asyncio
from continuity_fixture import AsyncCase
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import replay
import test_scheduler_consolidation as fixtures
from pisces_h01.continuity.scheduler import Scheduling

class StopPrecedence(AsyncCase):
    def exercise(self,force):
        async def run(j,t,g,p):
            owner=Cognition(fixtures.Dynamic.host(self,g))
            if force:
                drain=g.drain
                async def concurrent_stop():
                    await drain()
                    self.assertEqual(owner.done,"rounds")
                    await g.control("force")
                g.drain=concurrent_stop
            result=await asyncio.wait_for(owner.run(),20)
            closed=[j.detail(ref)["facts"] for ref in j.order if j.events[ref]["kind"]=="runtime.closed"][-1]
            print("closure phase",result["phase"],"signed closure",closed["reason"],"control",g.controls.reason,"units",len(p.calls),"pending",g.ledger.pending(),flush=True)
            self.assertEqual((result["started"],result["ended"]),(1,1))
            self.assertFalse(p.calls or g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            self.assertEqual(result["phase"],"force" if force else "rounds")
            self.assertEqual(closed["reason"],result["phase"])
            self.assertEqual(closed["initial_reason"],"rounds")
            self.assertEqual(closed["control_reason"],"force" if force else None)
            self.assertEqual(result["control_reason"],closed["control_reason"])
        self.drive(run,options=dict(workspace=True),rounds=1,
                   scheduling=Scheduling(exploration=False),rest_ms=0)
    def test_actual_force_during_graceful_shutdown_visible(self):self.exercise(True)
    def test_normal_round_end_preserved_without_control(self):self.exercise(False)
