"""Deterministic signed scope-stop race at actual maintenance/workspace gate."""
import asyncio
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch
from continuity_fixture import AsyncCase
from test_role_stop_admission import MailHarness
from pisces_h01.codec import Rejected
from pisces_h01.continuity import cognitiond
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import replay

class ProjectionScope(AsyncCase):
    def exercise(self, mode, boundary="maintenance"):
        async def run(j,t,g,p):
            seen=[]
            async def step(tid):
                seen.append(tid)
                raise AssertionError("revoked launch")
            async def stop():pass
            h=SimpleNamespace(g=g,authorize=None,watcher=True,closed=False,launches={},
                wake=asyncio.Event(),step=step,broker=SimpleNamespace(running={},stop=stop))
            dm=MailHarness(h,t)
            async def wait(seconds):
                if g.controls.scoped_stopped("monolith"):dm.go.set()
                await asyncio.sleep(.005)
            owner=Cognition(h,direct=dm,wait=wait)
            entered=asyncio.Event();proceed=Event();loop=asyncio.get_running_loop()
            board=g.compiler.workspace
            target=cognitiond if boundary=="maintenance" else board
            name="maintenance" if boundary=="maintenance" else "refresh"
            actual=getattr(target,name)
            def hold(*args,**kwargs):
                loop.call_soon_threadsafe(entered.set)
                if not proceed.wait(5):raise RuntimeError("barrier")
                if mode=="generic":raise Rejected("not_permitted")
                return actual(*args,**kwargs)
            with patch.object(target,name,hold):
                task=asyncio.create_task(owner.run())
                await asyncio.wait_for(entered.wait(),5)
                if mode=="force":await g.control("force")
                else:
                    await g.control("stop","monolith")
                    if mode=="guard":g.controls.guard=lambda:False
                proceed.set()
                result=await asyncio.wait_for(task,10)
            print(mode,boundary,"race",result["phase"],result["failures"],"control",g.controls.reason,
                  "responder",len(dm.outcomes),"provider",len(p.calls),"units",len(j.items("unit")),
                  "pending",g.ledger.pending(),flush=True)
            self.assertFalse(seen or g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            if mode=="scoped":
                self.assertEqual(result["phase"],"stop")
                self.assertFalse(result["failures"])
                self.assertEqual(len(dm.outcomes),1)
                self.assertTrue(dm.outcomes[0].usable)
                self.assertEqual([x[0].envelope["role"] for x in p.calls],["responder"])
            else:
                self.assertEqual(result["phase"],"force" if mode=="force" else "operator_stop" if mode=="guard" else "controller_error")
                self.assertFalse(dm.outcomes or p.calls or j.items("unit"))
        self.drive(run,paired_dm=True,options=dict(workspace=True),duration=120000,rounds=1)
    def test_scoped_stop_before_maintenance_does_not_cancel_independent_response(self):self.exercise("scoped")
    def test_scoped_stop_before_board_does_not_cancel_independent_response(self):self.exercise("scoped","board")
    def test_real_force_not_hidden(self):self.exercise("force")
    def test_global_guard_not_hidden(self):self.exercise("guard")
    def test_generic_rejection_not_hidden(self):self.exercise("generic")
