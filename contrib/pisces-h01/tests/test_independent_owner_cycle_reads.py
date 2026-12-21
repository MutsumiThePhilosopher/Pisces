"""Read counts during the actual owner.run cycle that launches ordinary work."""
import asyncio
from continuity_fixture import AsyncCase
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.scheduler import Scheduling
from test_role_stop_admission import MailHarness
import test_scheduler_consolidation as fixture

class OwnerCycleReads(AsyncCase):
    def test_one_mailbox_read_and_one_side_completion_on_launch_cycle(self):
        async def run(j,t,g,p):
            h=fixture.Dynamic.host(self,g)
            dm=MailHarness(h,t)
            owner=Cognition(h,direct=dm)
            reads=0;side=0;marks=[];cycle=[]
            base_ready=dm.ready;base_side=owner.finish_side;base_stop=owner.stop_reason;base_opportunity=owner.opportunity
            def ready():
                nonlocal reads
                reads+=1
                return base_ready()
            async def finish():
                nonlocal side
                side+=1
                return await base_side()
            def decide(*a,**k):
                # One side completion is already performed before stop_reason.
                cycle[:]=[reads,side-1]
                return base_stop(*a,**k)
            async def launch(*a,**k):
                prior=owner.foreground
                result=await base_opportunity(*a,**k)
                if prior is None and owner.foreground is not None:
                    marks.append((reads-cycle[0],side-cycle[1]))
                return result
            dm.ready=ready;owner.finish_side=finish;owner.stop_reason=decide;owner.opportunity=launch
            async def broker_stop():pass
            h.broker.stop=broker_stop
            report=await asyncio.wait_for(owner.run(),20)
            print("owner launch-cycle mailbox/side reads",marks,"phase",report["phase"],flush=True)
            self.assertEqual((report["phase"],report["started"],report["ended"]),("rounds",1,1))
            self.assertEqual(marks,[(1,1)])
            self.assertFalse(p.calls or g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,paired_dm=True,options=dict(workspace=True),rounds=1,scheduling=Scheduling(exploration=False))
