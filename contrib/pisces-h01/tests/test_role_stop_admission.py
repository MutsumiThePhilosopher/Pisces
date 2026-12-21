"""Signed role-only revocation during foreground arbitration is not global force."""
import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import patch

from continuity_fixture import AsyncCase,invoke
from pisces_h01.codec import Rejected
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import replay


class MailHarness:
    """Effect-free independent responder driver; actual Gateway/ledger."""
    def __init__(self,h,t):
        self.host,self.thread=h,t
        self.g=h.g
        self.error=None
        self.pending_dm=False
        self.queued,self.outbound_event,self.go=asyncio.Event(),asyncio.Event(),asyncio.Event()
        self.acting=asyncio.Lock()
        self.outbound=SimpleNamespace(ready=lambda:[],working=None)
        self.outcomes=[]
        self.role_after=None
    async def recover(self):
        pass
    async def collect(self):
        await self.g.drain_requested.wait()
    async def release_pending(self):
        pass
    def ready(self):
        return []
    def mailbox_count(self):
        return 0
    async def serve(self):
        while not self.g.draining and not self.g.controls.status("responder"):
            if self.go.is_set():
                self.role_after=self.g.controls.status("responder")
                out=await self.g.submit(invoke(self.thread,"responder"))
                self.outcomes.append(out)
                await self.g.control("stop")
                return
            await asyncio.sleep(.005)


class RoleStop(AsyncCase):
    def exercise(self,mode):
        async def run(j,t,g,p):
            seen=[]
            async def step(tid):
                seen.append(tid)
                raise AssertionError("revoked monolith launched")
            async def stop():
                pass
            h=SimpleNamespace(g=g,authorize=None,watcher=True,closed=False,
                launches={},wake=asyncio.Event(),step=step,
                broker=SimpleNamespace(running={},stop=stop))
            dm=MailHarness(h,t) if mode=="paired" else None
            async def wait(seconds):
                if dm and g.controls.status("monolith")=="role_stopped" and not g.controls.status():
                    dm.go.set()
                await asyncio.sleep(.005)
            owner=Cognition(h,direct=dm,wait=wait)
            signed=asyncio.Event()
            proceed=threading.Event()
            loop=asyncio.get_running_loop()
            emit=j.emit
            if mode=="before":
                def advance():
                    loop.call_soon_threadsafe(signed.set)
                    if not proceed.wait(5):
                        raise RuntimeError("barrier_timeout")
                g.peer_relay=SimpleNamespace(advance=advance)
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
                    if mode=="global":
                        await g.control("force")
                    elif mode=="forged":
                        status=g.controls.status
                        g.controls.status=lambda role=None: "role_stopped" if role=="monolith" else status(role)
                    else:
                        await g.control("stop","monolith")
                        if mode=="guard":
                            g.controls.guard=lambda:False
                finally:
                    proceed.set()
                result=await asyncio.wait_for(task,10)
            self.assertEqual(seen,[])
            self.assertEqual((result["started"],result["ended"]),(0,0))
            if mode=="global":
                self.assertEqual(result["phase"],"force")
                self.assertEqual(g.controls.reason,"force")
            elif mode=="guard":
                self.assertEqual(result["phase"],"operator_stop")
                self.assertEqual(g.controls.status(),"operator_stop")
                self.assertEqual(result["control_reason"],"operator_stop")
            elif mode=="forged":
                self.assertEqual(result["phase"],"controller_error")
                self.assertEqual(g.controls.reason,"force")
                self.assertEqual(result["control_reason"],"force")
            elif mode=="paired":
                self.assertEqual(result["phase"],"stop",result)
                self.assertEqual(g.controls.reason,"stop")
                self.assertIsNone(dm.role_after)
                self.assertEqual(len(dm.outcomes),1)
                self.assertTrue(dm.outcomes[0].usable)
                self.assertEqual([x[0].envelope["role"] for x in p.calls],["responder"])
                self.assertEqual(result["failures"],[])
            else:
                self.assertEqual(result["phase"],"monolith_stopped",result)
                self.assertIsNone(g.controls.reason)
                self.assertEqual(g.controls.status("responder"),None)
                self.assertEqual(result["failures"],[])
            facts=[j.detail(k)["facts"] for k in j.order if j.events[k]["kind"]=="runtime.control"]
            if mode in ("guard","forged"):
                closure=[j.detail(k)["facts"] for k in j.order if j.events[k]["kind"]=="runtime.closed"][-1]
                self.assertEqual(closure["reason"],result["phase"])
                self.assertEqual(closure["initial_reason"],result["phase"])
                self.assertEqual(closure["control_reason"],result["control_reason"])
            if mode in ("role","paired","before"):
                rt=j.get("runtime",g.grant.id)
                if mode=="before":
                    self.assertIsNone(rt)
                else:
                    self.assertEqual((rt.data["state"],rt.data["phase"],rt.data["started"]),
                                     ("released","role_stopped",0))
                self.assertEqual(facts[0]["role"],"monolith")
                self.assertFalse(any(x["reason"]=="force" and x["role"] is None for x in facts))
            elif mode=="forged":
                self.assertFalse(g.controls.disabled)
                self.assertTrue(any(x["reason"]=="force" and x["role"] is None for x in facts))
            self.assertFalse(g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,paired_dm=mode=="paired",options=dict(workspace=True),duration=120000,rounds=1)

    def test_role_only_stop_after_arbitration_is_not_global_force(self):
        self.exercise("role")

    def test_role_only_stop_leaves_independent_responder_authority(self):
        self.exercise("paired")

    def test_role_stop_during_pre_arbitration_await_never_selects_lease(self):
        self.exercise("before")

    def test_role_stop_cannot_hide_actual_global_owner_guard_loss(self):
        self.exercise("guard")

    def test_unproved_role_status_cannot_bypass_global_fail_closed(self):
        self.exercise("forged")

    def test_actual_global_force_still_stops_all_lanes(self):
        self.exercise("global")
