"""Same signed queued mail is not four new attention events."""
import asyncio
import dataclasses
from types import SimpleNamespace
from continuity_fixture import AsyncCase,invoke
import test_managed_direct as direct_fixture
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.communication import CONVERSATION
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import change,replay,uuid4
from pisces_h01.continuity.native import Slice
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads

class UnifiedFairness(AsyncCase):
    setUp=direct_fixture.Direct.setUp
    post=direct_fixture.Direct.post
    def test_same_unanswered_frontier_competes_after_first_round(self):
        async def run(j,t,g,p):
            other=Threads(j).open("Second open work")
            h=Host(g,self.native)
            dm=Paired(h,self.store,self.start,route=lambda _:((t,),()))
            tok=self.post("A question that remains uncomposed")
            self.assertEqual(await dm.poll(),tok)
            version=j.get("reply",tok).data["version"]
            seen=[]
            async def step(tid):
                sid=uuid4()
                j.emit("focus.acquired",[change("service",sid,None,dict(owner=j.epoch,state="active",segment=sid,thread=tid,role="monolith",at=j.clock()))])
                out=await g.submit(dataclasses.replace(invoke(tid),segment=sid))
                self.assertTrue(out.usable)
                self.assertEqual(bool(p.calls[-1][0].manifest.get("first_reply")),tid==t)
                self.assertEqual(j.get("reply",tok).data["author"],t)
                seen.append(tid)
                old=j.get("service",sid)
                j.emit("focus.yielded",[change("service",sid,old,dict(old.data,state="closed",run=None,code=0,units=[out.id],jobs=[],errors=[],reason="local_final"))],[old.ref])
                return Slice(sid,"monolith",tid,None,0,[out.id],[],[],"local_final")
            h.step=step
            owner=Cognition(h,direct=dm)
            owner.eligible_threads=lambda:[t,other]
            for _ in range(4):
                await owner.opportunity()
                self.assertIsNotNone(owner.foreground)
                await owner.foreground
                await owner.finish()
            print("same frontier allocation",seen.count(t),seen.count(other),"first",seen[0]==t,"provider",len(p.calls),"pending",g.ledger.pending(),flush=True)
            self.assertEqual(seen[0],t)
            self.assertEqual((owner.started,owner.ended),(4,4))
            self.assertEqual(len(p.calls),4)
            self.assertFalse(g.ledger.pending())
            self.assertEqual(j.get("reply",tok).data["state"],"queued")
            self.assertEqual(j.get("reply",tok).data["version"],version)
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            self.assertEqual((seen.count(t),seen.count(other)),(2,2))
        self.drive(run,paired_dm=True,options=dict(workspace=True),rounds=4,
            scheduling=Scheduling(shared_mind=True,unified_agency=True,retain_focus=False,lease=1),rest_ms=0)
