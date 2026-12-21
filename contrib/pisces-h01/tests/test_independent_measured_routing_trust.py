"""An operator reconciliation's provided elapsed value is not live routing telemetry."""
import asyncio
from continuity_fixture import AsyncCase,Provider,invoke
from pisces_h01.continuity.journal import replay,uuid4
from pisces_h01.continuity.ledger import bound_receipt,unknown
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling,Arbiter
from pisces_h01.continuity.threads import Threads

class RoutingTrust(AsyncCase):
    def test_reconciled_elapsed_never_selects_fresh_lane(self):
        async def completed(packet,activity,q):
            await asyncio.sleep(.25)
            return bound_receipt(packet,"completed",effective=packet.envelope["effort"],activity=uuid4(),
                  response="a complete result",usage=dict(in_tok=121,out_tok=58,cached=36),calls=1,retries=0)
        async def lost(packet,activity,q):
            return unknown(packet,"lost_stream")
        terra=Backend("codex","gpt-offline-terra","codex_ephemeral",12,("synthetic",),max_output=1024)
        flash=Backend("deepseek","deepseek-flash","text",12,("synthetic",),max_output=1024)
        peer=Provider(flash,lost)
        async def run(j,t,g,p):
            p.respond=completed
            ts=Threads(j)
            def fresh():return ts.open("Same independent test")
            for _ in range(3):
                o=await g.submit(invoke(fresh(),preferred_backend="codex"))
                self.assertTrue(o.usable)
                late=await g.submit(invoke(fresh(),preferred_backend="deepseek"))
                self.assertEqual(late.state,"unknown")
                packet=peer.calls[-1][0]
                proof=bound_receipt(packet,"completed",effective=packet.envelope["effort"],activity=uuid4(),
                   response="a late completed result",usage=dict(in_tok=121,out_tok=58,cached=36),calls=1,retries=0)
                row=await g.reconcile(proof,elapsed_ms=1)
                self.assertEqual(j.events[row.ref]["kind"],"compute.reconciled")
                self.assertEqual(row.data["elapsed_ms"],1)
            peer.respond=completed
            out=await g.submit(invoke(fresh()))
            self.assertTrue(out.usable)
            row=j.get("unit",out.id)
            print("route after operator reconciliations",row.data["provider"],row.data.get("routing"),flush=True)
            self.assertEqual(row.data["provider"],"codex")
            self.assertNotEqual(row.data.get("routing",{}).get("basis"),"elapsed_ms_high_confidence")
            self.assertFalse(g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,profile=terra,extra=(peer,),calls=24,receive=1024,
              scheduling=Scheduling(image_cognition=True,measured_routing=True),options=dict(workspace=True))

    def test_default_off_retains_old_signed_focus_policy_and_counters(self):
        from types import SimpleNamespace
        from pisces_h01.continuity.cognitiond import Cognition
        from pisces_h01.continuity.journal import change
        from pisces_h01.continuity.scheduler import Ready
        async def run(j,t,g,p):
            other=Threads(j).open("Second ready thread")
            a=Arbiter(g.cfg)
            plan=a.decide([Ready(t),Ready(other)])
            a.commit(plan);a.settle(plan["winner"],123)
            old=a.snapshot()
            old["policy"].pop("measured_routing",None)
            old["policy"].pop("h02_dynamics",None)
            # A genuine older policy snapshot with identical default behavior.
            j.emit("runtime.clock",[change("focus","period",None,old)],[j.get("thread",t).ref,j.get("thread",other).ref])
            h=SimpleNamespace(g=g,authorize=None)
            owner=Cognition(h)
            now=owner.arbiter.snapshot()
            print("old focus count",old["count"],"restored",now["count"],"old cost",old["cost"],"restored",now["cost"],flush=True)
            self.assertEqual(now,old)
            self.assertFalse(p.calls or g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,options=dict(workspace=True))
