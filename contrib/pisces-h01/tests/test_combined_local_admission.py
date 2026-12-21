"""Independent synthetic red cases; no model API, actual Gateway/Journal/controller."""
import asyncio
from types import SimpleNamespace
from unittest.mock import patch
from continuity_fixture import AsyncCase,Provider,invoke
from dataclasses import replace
from pisces_h01.continuity.native import Slice
from pisces_h01.continuity.journal import change
from pisces_h01.continuity.journal import uuid4
from pisces_h01.codec import Fault,Rejected,canonical
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads

def opts(admitted=8):
    return dict(calls=12,receive=1024,
      extra=(Provider(Backend("deepseek","deepseek-flash","text",6,("synthetic",),max_output=1024)),),
      scheduling=Scheduling(admitted=admitted,image_cognition=True,image_recall=True),
      options=dict(workspace=True,common_attention=True))

class CombinedLocalAdmission(AsyncCase):
    def test_valid_excess_recall_readers_do_not_globally_stop(self):
        async def run(j,t,g,p):
            # Default is8; use admitted2 and exactly3 valid ordinary readers
            # to demonstrate same normal workload overload.
            ts=Threads(j)
            ts.open("Another independent current query")
            ts.open("Third independent current query")
            launches=[]
            async def step(tid):
                launches.append(tid)
                sid=uuid4(); j.emit("focus.acquired",[change("service",sid,None,
                    dict(owner=j.epoch,state="active",segment=sid,thread=tid,role="monolith",at=j.clock()))])
                out=await g.submit(replace(invoke(tid,preferred_backend="codex"),segment=sid))
                self.assertTrue(out.usable)
                old=j.get("service",sid)
                j.emit("focus.yielded",[change("service",sid,old,dict(old.data,state="closed",
                    run=None,code=0,units=[out.id],jobs=[],errors=[],reason="local_final"))],[old.ref])
                return Slice(sid,"monolith",tid,None,0,[out.id],[],[],"local_final")
            async def stop():pass
            h=SimpleNamespace(g=g,authorize=None,watcher=True,closed=False,launches={},
                             wake=asyncio.Event(),step=step,broker=SimpleNamespace(running={},stop=stop))
            owner=Cognition(h)
            # Valid synthetic candidates; no internet or external encoder.
            board=g.compiler.workspace
            g.image_cognition.memory_encoder=lambda texts:[(1.,0.) for x in texts]
            with patch.object(board,"_collect",return_value=([],"normal",2,12000,[],0)):
                report=await asyncio.wait_for(owner.run(),10)
            print("capacity report",report["phase"],report["failures"],
                  "controls",g.controls.reason,"provider calls",len(p.calls),
                  "ledger pending",g.ledger.pending(),"launches",len(launches),flush=True)
            self.assertEqual(len(p.calls),1)
            self.assertFalse(g.ledger.pending())
            self.assertEqual((report["started"],report["ended"]),(1,1))
            self.assertTrue(j.get("cursor","board").data["recall_window"]["deferred_eligible"]>0)
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            self.assertNotEqual(report["phase"],"controller_error",
                       "ordinary valid recall-reader overflow must be scoped, not whole-controller force")
        self.drive(run,rounds=1,**opts(2))

    def check_encoder(self, exc):
        async def run(j,t,g,p):
            ts=Threads(j);source=ts.open("Old tide record",delta={"note":"Earlier tide observation."})
            ts.transition(source,1,"dormant","Saved visible evidence")
            reader=ts.open("tide observation")
            board=g.compiler.workspace
            calls=[];error=None
            def fail(texts):
                calls.append(len(texts))
                raise exc("Synthetic optional local encoder failure")
            g.image_cognition.memory_encoder=fail
            before=g.ledger.report()["used"]
            with patch.object(board,"_collect",return_value=([],"normal",3,12000,[],0)):
                try:out=await g.submit(invoke(reader,preferred_backend="codex"))
                except (Fault,Rejected) as e:error=str(e);out=None
            print("encoder",calls,error,"controls",g.controls.reason,
                  "before",before,"used",g.ledger.report()["used"],
                  "providers",len(p.calls),"units",len(j.items("unit")),
                  "pending",g.ledger.pending(),flush=True)
            self.assertTrue(calls,"actual optional encoder boundary exercised")
            self.assertIsNone(g.controls.reason,"pure pre-reserve optional encoder index failure should lexical fallback")
            self.assertTrue(out and out.usable)
            self.assertEqual(len(p.calls),1)
            self.assertFalse(g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,**opts())

    def test_optional_local_encoder_index_error_does_not_force_gateway(self):self.check_encoder(IndexError)
    def test_optional_local_encoder_key_error_does_not_force_gateway(self):self.check_encoder(KeyError)


    def test_bounded_recall_rotates_on_signed_services_and_reserves_foreground(self):
        async def run(j,t,g,p):
            ts=Threads(j)
            readers=[t]+[ts.open(f"Unique recall topic {i}") for i in range(4)]
            names={j.get("thread",tid).data["topic"] for tid in readers}
            board=g.compiler.workspace
            seen=[]
            with patch.object(board,"_collect",return_value=([],"normal",2,12000,[],0)), \
                 patch.object(g.image_cognition,"_memory",side_effect=lambda scope,q,**kw:seen.append(q) or []):
                # Every individual recall nomination pass is bounded. Signed
                # services (not board refresh count) move the window.
                visited=set()
                for _ in range(len(readers)):
                    seen.clear()
                    await board.update(reader=readers[-1])
                    self.assertLessEqual(len(seen),2)
                    self.assertIn(j.get("thread",readers[-1]).data["topic"],seen)
                    visited.update(seen)
                    audit=j.get("cursor","board").data["recall_window"]
                    self.assertEqual(audit["inspected"],3)
                    self.assertEqual(audit["queried"],2)
                    self.assertEqual(audit["uninspected"],2)
                    self.assertTrue(audit["foreground_reserved"])
                    prior=j.get("focus",g.grant.id)
                    out=await g.submit(invoke(readers[-1],preferred_backend="codex"))
                    self.assertTrue(out.usable)
                    after=j.get("focus",g.grant.id)
                    self.assertEqual(after.data["count"],(prior.data["count"] if prior else 0)+1)
                self.assertTrue(names<=visited,(names,visited))
            self.assertEqual(len(p.calls),len(readers))
            for _,wire in p.calls:
                self.assertNotIn("recall_window", canonical(wire))
                self.assertNotIn("deferred_eligible", canonical(wire))
            self.assertFalse(g.ledger.pending())
            self.assertIsNone(g.controls.reason)
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            print("bounded rotation",len(visited),"of",len(names),"across",len(p.calls),"signed service calls")
        kwargs=opts(2)
        kwargs["scheduling"]=Scheduling(admitted=2,queue=3,image_cognition=True,image_recall=True)
        self.drive(run,**kwargs)

    def test_encoder_nonoptional_integrity_fault_still_fails_closed(self):
        async def run(j,t,g,p):
            ts=Threads(j);source=ts.open("Old tide record",delta={"note":"Earlier tide observation."})
            ts.transition(source,1,"dormant","Saved visible evidence")
            reader=ts.open("tide observation")
            board=g.compiler.workspace
            def fail(texts):
                raise Fault("synthetic_integrity_fault")
            g.image_cognition.memory_encoder=fail
            with patch.object(board,"_collect",return_value=([],"normal",3,12000,[],0)):
                with self.assertRaises(Fault):await g.submit(invoke(reader,preferred_backend="codex"))
            self.assertEqual(g.controls.reason,"force")
            self.assertFalse(p.calls or j.items("unit") or g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,**opts())
