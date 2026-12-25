"""Reconstructed original native workspace negative probe; fake wires only."""
from dataclasses import replace
from unittest.mock import patch
from continuity_fixture import AsyncCase,Provider,invoke
from pisces_h01.continuity.journal import Journal,replay
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.workspace import optional
from test_workspace import continuity
from .contracts import ConcernEvent,Opportunity
from .native_projection import BoundSample,TypedSample,SOURCE,encode_sample,read_native_projection
from .concerns import reduce,nominations

class NativeWorkspaceBoundary(AsyncCase):
    settings={"identity_scope":"informed_test"}
    def opts(self):
        return dict(calls=8,receive=1024,
                    extra=(Provider(Backend("deepseek","deepseek-flash","text",4,
                                           ("synthetic",),max_output=1024)),),
                    journal=Journal(self.control,clock=self.clock,
                                    monotonic=lambda:self.clock()/1000),
                    clock=dict(now=self.clock,monotonic=lambda:self.clock()/1000),
                    scheduling=Scheduling(image_cognition=True,image_recall=False,
                                          background=3,workspace_tokens=4096),
                    options=dict(workspace=True,common_attention=True))
    def test_unmodified_native_workspace_and_unsupported_candidate_probe(self):
        async def run(j,thread,g,p):
            sample=TypedSample("fixture-owner","care-scope","draft-status",None)
            native=Observation(SOURCE,"care.boundary",1,self.clock(),encode_sample(sample),
                               "synthetic",phase="final",coverage="covered",threads=(thread,))
            await g.inbox.receive(native)
            ref=j.get("inbox",native.id,required=True).ref
            source=BoundSample(ref,sample)
            independent=Threads(j).open("Independent reading",delta={
                "continuations":["Resume unrelated reading"]})
            unrelated=Observation("instrument","independent",1,self.clock(),
                                  "Independent sensor activity","synthetic",
                                  phase="final",coverage="covered",threads=(independent,))
            await g.inbox.receive(unrelated)
            other_ref=j.get("inbox",unrelated.id,required=True).ref
            events=(ConcernEvent("permit-gap",self.clock(),sample.scope,"observe",
                Opportunity("draft-gap",sample.subject,sample.scope,
                            "check missing draft status",(ref,),1,1,1,1,self.clock())),)
            def project():
                v=read_native_projection(self.control,bindings=(source,),
                    subject=sample.subject,scope=sample.scope,thread=thread,
                    now=self.clock(),allowed_refs={ref})
                return v,nominations(reduce(events,sample.scope,self.clock(),v.allowed_refs),
                                     allowed_refs=v.allowed_refs)
            view,care=project()
            self.assertEqual(view.allowed_refs,{ref})
            self.assertEqual(len(care),1)
            workspace=g.compiler.workspace
            await workspace.update(reader=thread)
            await workspace.drain()
            baseline=j.get("cursor","board",required=True)
            base_items=[j.get("workspace",x).data["content"] for x in baseline.data["selected"]]
            self.assertTrue(any(x["kind"]=="common_observation" and x["refs"]==[ref]
                                for x in base_items))
            self.assertFalse(any(x["data"].get("reading")=="Check missing draft status"
                                 for x in base_items))
            self.assertFalse(p.calls)
            original_collect=workspace._collect
            candidate=optional("coverage_gap",dict(reading="Check missing draft status"),
                               [ref],self.clock(),care[0]["priority"])
            cid=candidate["id"]
            def probe_collect(raw,now):
                items,pressure,cap,budget,revisions,cooldown=original_collect(raw,now)
                _,fresh=project()
                return (items+([candidate] if fresh else []),pressure,cap,budget,
                        revisions,cooldown)
            with patch.object(workspace,"_collect",side_effect=probe_collect):
                await workspace.update(reader=thread)
                await workspace.drain()
                board=j.get("cursor","board",required=True)
                self.assertIn(cid,board.data["selected"])
                row=j.get("workspace",cid,required=True)
                self.assertEqual(row.data["content"]["refs"],[ref])
                self.assertTrue(workspace.alive(row,cid))
                self.assertEqual(j.get("access","expect."+cid).data["state"],"revisit")
                self.assertTrue(any(j.get("workspace",x).data["content"]["refs"]==[other_ref]
                                    for x in board.data["selected"]))
                self.assertLessEqual(board.data["charged"],board.data["budget"])
                result=await g.submit(invoke(thread,preferred_backend="codex"))
                self.assertTrue(result.usable)
                pkt,wire=p.calls[-1]
                self.assertTrue(any(c["kind"]=="coverage_gap" and
                           c["body"].get("reading")=="Check missing draft status"
                           for c in continuity(wire).get("image_workspace",[])))
                self.assertTrue(g.valid(pkt.envelope))
                peer=g.providers["deepseek"]
                another=await g.submit(invoke(independent,preferred_backend="deepseek"))
                self.assertTrue(another.usable)
                self.assertTrue(any(c["kind"]=="coverage_gap" and
                    c["body"].get("reading")=="Check missing draft status"
                    for c in continuity(peer.calls[-1][1]).get("image_workspace",[])))
                self.clock.advance(1)
                await g.inbox.receive(replace(native,revision=2,phase="deleted",coverage="missing"))
                current,fresh=project()
                self.assertFalse(current.allowed_refs)
                self.assertFalse(fresh)
                self.assertTrue(workspace.alive(row,cid))
                self.assertIn(cid,j.get("cursor","board").data["selected"])
                await workspace.update(reader=thread)
                await workspace.drain()
                self.assertNotIn(cid,j.get("cursor","board").data["selected"])
                self.assertEqual(len(p.calls),1)
                self.assertEqual(len(peer.calls),1)
                self.assertFalse(j.items("action"))
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,**self.opts())
