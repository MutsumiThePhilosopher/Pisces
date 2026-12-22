"""An owner-cycle read snapshot removes duplicate queue observation, never authority."""
import asyncio
from types import SimpleNamespace
from continuity_fixture import AsyncCase
from pisces_h01.continuity.cognitiond import Cognition,_mailbox_reader
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.scheduler import Scheduling
import test_scheduler_consolidation as fixture

class MailboxSnapshot(AsyncCase):
    def exercise(self,mode):
        async def run(j,t,g,p):
            h=fixture.Dynamic.host(self,g)
            reads=[];side=[]
            dm=SimpleNamespace(host=h,error=None,pending_dm=False,
                ready=lambda:(reads.append(1) or []),
                outbound=SimpleNamespace(ready=lambda:[],working=None),
                acting=asyncio.Lock())
            owner=Cognition(h,direct=dm)
            orig=owner.finish_side
            async def finish():side.append(1);await orig()
            owner.finish_side=finish
            # Mirrors run's one synchronous decision before opportunity:
            # collecting side completions once, then sharing observed mailbox.
            await owner.finish_side()
            facts=_mailbox_reader(owner)
            self.assertIsNone(owner.stop_reason(facts))
            if mode=="role":await g.control("stop","monolith")
            if mode=="held":dm.outbound.working=t
            await owner.opportunity(facts)
            self.assertEqual((len(reads),len(side)),(1,1))
            if mode=="normal":
                self.assertIsNotNone(owner.foreground)
                await owner.foreground
                await owner.finish()
                self.assertEqual((owner.started,owner.ended),(1,1))
            else:
                self.assertIsNone(owner.foreground)
                self.assertEqual(owner.started,0)
            self.assertFalse(g.ledger.pending() or p.calls)
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            print(mode,"ready reads",len(reads),"side completion checks",len(side),"started",owner.started,flush=True)
        self.drive(run,paired_dm=True,options=dict(workspace=True),
                   scheduling=Scheduling(exploration=False))
    def test_observational_read_shared_only_once(self):self.exercise("normal")
    def test_actual_role_revocation_after_snapshot_still_blocks(self):self.exercise("role")
    def test_actual_held_outbound_after_snapshot_still_blocks(self):self.exercise("held")
