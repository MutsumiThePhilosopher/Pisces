"""Real signed foreground arbitration with deterministic drain/revoke barrier."""
import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import patch

from continuity_fixture import AsyncCase
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.cognitive_view import activity
from pisces_h01.continuity.journal import change,replay,uuid4
from pisces_h01.continuity.native import Slice


class ForegroundAdmission(AsyncCase):
    def exercise(self,mode):
        async def run(j,t,g,p):
            seen=[]
            async def step(tid):
                seen.append(tid)
                sid=uuid4()
                j.emit("focus.acquired",[change("service",sid,None,
                       dict(owner=j.epoch,state="active",segment=sid,
                            thread=tid,role="monolith",at=j.clock()))])
                old=j.get("service",sid)
                j.emit("focus.yielded",[change("service",sid,old,
                       dict(old.data,state="closed",run=None,code=0,
                            units=[],jobs=[],errors=[],reason="local_final"))],[old.ref])
                return Slice(sid,"monolith",tid,None,0,[],[],[],"local_final")
            async def stop():
                pass
            h=SimpleNamespace(g=g,authorize=None,watcher=True,closed=False,
                    launches={},wake=asyncio.Event(),step=step,
                    broker=SimpleNamespace(running={},stop=stop))
            owner=Cognition(h)
            if mode=="normal":
                report=await asyncio.wait_for(owner.run(),5)
                self.assertEqual((report["phase"],report["started"],report["ended"]),("rounds",1,1))
                self.assertEqual(seen,[t])
            else:
                signed=asyncio.Event()
                proceed=threading.Event()
                loop=asyncio.get_running_loop()
                emit=j.emit
                def hold(kind,changes=(),*args,**kwargs):
                    row=emit(kind,changes,*args,**kwargs)
                    if kind=="focus.arbitration" and any(c["collection"]=="runtime" for c in changes):
                        loop.call_soon_threadsafe(signed.set)
                        if not proceed.wait(5):
                            raise RuntimeError("barrier_timeout")
                    return row
                with patch.object(j,"emit",hold):
                    task=asyncio.create_task(owner.run())
                    await asyncio.wait_for(signed.wait(),5)
                    try:
                        if mode=="drain":
                            await g.drain()
                        else:
                            await g.control("force")
                    finally:
                        proceed.set()
                    report=await asyncio.wait_for(task,5)
                self.assertEqual(seen,[])
                self.assertEqual((report["phase"],report["started"],report["ended"]),(mode,0,0))
                if mode=="drain":
                    self.assertEqual(report["failures"],[])
                else:
                    self.assertEqual(g.controls.reason,"force")
            events=[j.detail(k) for k in j.order if j.events[k]["kind"]=="focus.arbitration"]
            row=next(c["data"] for event in events for c in event["changes"] if c["collection"]=="runtime")
            # Arbitration certifies the lease, not a process launch.
            self.assertEqual(row["lease"],1)
            self.assertEqual(row["started"],0)
            final=j.get("runtime",g.grant.id).data
            self.assertEqual(final["state"],"released")
            self.assertEqual(final["started"],report["started"])
            self.assertEqual(final["ended"],report["ended"])
            self.assertFalse(activity(j,t)[0]["focus"])
            closed=next(j.detail(k)["facts"] for k in j.order if j.events[k]["kind"]=="runtime.closed")
            self.assertEqual((closed["attempted"],closed["returned"]),
                             (report["started"],report["ended"]))
            if mode=="drain":
                self.assertEqual(closed["blockers"],[])
                self.assertFalse(closed["blocked"])
            self.assertFalse(p.calls or g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,options=dict(workspace=True),rounds=1)

    def test_drain_after_signed_arbitration_is_no_launch_and_clean_close(self):
        self.exercise("drain")

    def test_force_after_signed_arbitration_remains_real_stop(self):
        self.exercise("force")

    def test_normal_lease_still_records_actual_launch_and_release(self):
        self.exercise("normal")
