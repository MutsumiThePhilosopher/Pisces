"""Recovered candidate positive test with actual native fake-wire runtime."""
from dataclasses import replace
from continuity_fixture import AsyncCase,invoke
from pisces_h01.codec import hashed
from pisces_h01.continuity.care_candidate import CareReview,KIND
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity.inbox import Observation
from test_workspace import continuity
from .contracts import ConcernEvent,Opportunity
from .native_projection import TypedSample, BoundSample, SOURCE, encode_sample, read_native_projection
from .concerns import nominations,reduce
from . import test_native_workspace_path as fixtures

class SafeCandidate(AsyncCase):
    settings={"identity_scope":"informed_test"}
    opts=fixtures.NativeWorkspaceBoundary.opts

    def test_current_scoped_and_withdrawn_even_before_refresh(self):
        reviews=[]
        opts=self.opts()
        opts["options"]["care_reviews"]=lambda:tuple(reviews)
        async def run(j,thread,g,p):
            sample=TypedSample("fixture-owner","care-scope","draft-status",None)
            content=encode_sample(sample)
            raw=Observation(SOURCE,"care.candidate",1,self.clock(),content,"synthetic",
                            phase="final",coverage="covered",threads=(thread,))
            await g.inbox.receive(raw)
            ref=j.get("inbox",raw.id,required=True).ref
            binding=BoundSample(ref,sample)
            other=Threads(j).open("Independent cognition",delta={
                "continuations":["Independent reading"]})
            o=Observation("instrument","other",1,self.clock(),"Independent sensor",
                          "synthetic",phase="final",coverage="covered",threads=(other,))
            await g.inbox.receive(o)
            other_ref=j.get("inbox",o.id,required=True).ref
            typed=read_native_projection(self.control,bindings=(binding,),
                    subject=sample.subject,scope=sample.scope,thread=thread,
                    now=self.clock(),allowed_refs={ref})
            obs=ConcernEvent("concern",self.clock(),sample.scope,"observe",
                        Opportunity("draft",sample.subject,sample.scope,
                                    "Check missing draft status",(ref,),1,1,1,1,self.clock()))
            card,=nominations(reduce((obs,),sample.scope,self.clock(),typed.allowed_refs),
                              allowed_refs=typed.allowed_refs)
            review=CareReview(thread,sample.subject,sample.scope,card["body"]["goal"],
                              card["refs"],(hashed(content),),card["priority"],
                              self.clock()+10000)
            board=g.compiler.workspace
            reviews.extend((replace(review,thread=other),replace(review,content_hashes=("0"*64,)),
                            replace(review,refs=(other_ref,)),replace(review,scope="unrelated-scope"),
                            replace(review,subject="wrong-subject")))
            await board.update(reader=thread)
            await board.drain()
            self.assertFalse(any(j.get("workspace",i).data["content"]["kind"]==KIND
                                 for i in j.get("cursor","board").data["selected"]))
            reviews[:]=[review]
            await board.update(reader=thread)
            await board.drain()
            current=j.get("cursor","board")
            cid,=[i for i in current.data["selected"]
                  if j.get("workspace",i).data["content"]["kind"]==KIND]
            row=j.get("workspace",cid)
            self.assertTrue(board.alive(row,cid))
            self.assertTrue(any(j.get("workspace",i).data["content"]["refs"]==[other_ref]
                                for i in current.data["selected"]))
            good=await g.submit(invoke(thread,preferred_backend="codex"))
            self.assertTrue(good.usable)
            pkt,wire=p.calls[-1]
            seen,=[x for x in continuity(wire).get("image_workspace",[]) if x["kind"]==KIND]
            self.assertEqual(seen["body"]["goal"],review.goal)
            self.assertNotIn("review_digest",seen["body"])
            self.assertTrue(g.valid(pkt.envelope))
            peer=g.providers["deepseek"]
            independent=await g.submit(invoke(other,preferred_backend="deepseek"))
            self.assertTrue(independent.usable)
            self.assertFalse(any(x["kind"]==KIND for x in
                                  continuity(peer.calls[-1][1]).get("image_workspace",[])))
            reviews.clear()
            self.assertFalse(board.alive(row,cid))
            reviews[:]=[review]
            self.assertTrue(board.alive(row,cid))
            before=[]
            async def revoke(pkt,activity,wire):
                self.assertTrue(any(x["kind"]==KIND for x in
                                    continuity(wire).get("image_workspace",[])))
                self.assertTrue(g.valid(pkt.envelope,allow_pending=True))
                await g.inbox.receive(replace(raw,revision=2,phase="deleted",coverage="missing"))
                self.assertIn(cid,j.get("cursor","board").data["selected"])
                self.assertFalse(board.alive(row,cid))
                self.assertFalse(g.valid(pkt.envelope,allow_pending=True))
                before.append(pkt)
                return "Synthetic result no effect permitted"
            p.respond=revoke
            stopped=await g.submit(invoke(thread,preferred_backend="codex"))
            self.assertEqual(len(before),1)
            self.assertFalse(stopped.usable)
            self.assertFalse(g.valid(before[0].envelope))
            self.assertFalse(j.items("action"))
            self.assertFalse(g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,**opts)
