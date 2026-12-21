"""Selected thread changes via signed transition before native entry."""
import asyncio
from unittest.mock import patch
from continuity_fixture import AsyncCase
from pisces_h01.codec import Rejected
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import NativeSelectionDeclined
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity.scheduler import Scheduling
import test_scheduler_consolidation as fixture

class StaleNativeSelection(AsyncCase):
    def exercise(self,mode,rest=0):
        async def run(j,t,g,p):
            other=Threads(j).open("Second work")
            h=fixture.Dynamic.host(self,g)
            actual_step=h.step
            seen=[]
            async def step(tid):
                seen.append(tid)
                if len(seen)==1:
                    if mode=="generic":raise Rejected("not_admitted")
                    if mode=="forged":raise NativeSelectionDeclined(tid,Threads(j).get(tid)[0].ref)
                    Threads(j).transition(tid,Threads(j).get(tid)[0].version,"dormant","Concurrent signed revision")
                    return await Host.step(h,tid)
                return await actual_step(tid)
            h.step=step
            owner=Cognition(h)
            owner.eligible_threads=lambda:[t] if not seen else [other]
            result=await asyncio.wait_for(owner.run(),20)
            print(mode,"allocation",len(seen),"started",result["started"],"ended",result["ended"],"phase",result["phase"],"failures",result["failures"],"provider",len(p.calls),"pending",g.ledger.pending(),flush=True)
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            self.assertFalse(p.calls or g.ledger.pending())
            if mode=="signed":
                self.assertEqual(result["phase"],"rounds")
                self.assertEqual((result["started"],result["ended"]),(1,1))
                self.assertEqual(len(seen),2)
                self.assertEqual(seen[-1],other)
                self.assertFalse(result["failures"])
            else:
                self.assertEqual(result["phase"],"not_admitted")
                self.assertEqual(len(seen),1)
                self.assertEqual(result["failures"],["not_admitted" if mode=="generic" else "thread_changed_before_native_entry"])
        self.drive(run,options=dict(workspace=True),rounds=1,
                   scheduling=Scheduling(exploration=False),rest_ms=rest)
    def test_actual_signed_nonrunnable_thread_does_not_stop_peer(self):self.exercise("signed")
    def test_unused_selection_does_not_start_explicit_rest(self):self.exercise("signed",300000)
    def test_forged_typed_rejection_without_signed_change_fails_closed(self):self.exercise("forged")
    def test_generic_rejection_is_not_typed_decline(self):self.exercise("generic")
