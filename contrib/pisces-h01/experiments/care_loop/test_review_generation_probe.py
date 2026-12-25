"""Negative fixture: signed synthetic review revoke/regrant within one native owner."""
from dataclasses import replace
from continuity_fixture import AsyncCase,invoke
from pisces_h01.codec import canonical,hashed,key
from pisces_h01.continuity.care_candidate import CareReview,KIND
from pisces_h01.continuity.grounded_motivation import observation
from pisces_h01.continuity.inbox import Observation
from test_workspace import continuity
from .native_projection import TypedSample,SOURCE,encode_sample
from .test_native_workspace_candidate import SafeCandidate as Setup

class ReviewGenerationProbe(AsyncCase):
    settings={"identity_scope":"informed_test"}
    opts=Setup.opts

    def test_old_review_becomes_live_again(self):
        grant_head=[None]
        reviews=[]
        def callback():
            if grant_head[0] is None:return ()
            jj=journal[0]
            head=jj.get("stream",key("segment","synthetic.care-review","care.review"))
            row=jj.get("inbox",head.data["id"]) if head else None
            if not row or row.ref!=grant_head[0]:return ()
            import json
            return tuple(reviews) if json.loads(row.data["observation"]["content"])["allowed"] else ()
        journal=[]
        opts=self.opts()
        opts["options"]["care_reviews"]=callback
        async def run(j,thread,g,p):
            journal.append(j)
            sample=TypedSample("fixture-owner","care-scope","draft",None)
            content=encode_sample(sample)
            raw=Observation(SOURCE,"care.subject",1,self.clock(),content,"synthetic",
                            phase="final",coverage="covered",threads=(thread,))
            await g.inbox.receive(raw)
            ref=j.get("inbox",raw.id).ref
            review=CareReview(thread,sample.subject,sample.scope,"Check draft",(ref,),
                              (hashed(content),),1,self.clock()+100000)
            reviews.append(review)
            def control(revision,allowed):
                return Observation("synthetic.care-review","care.review",revision,self.clock(),
                                   canonical(dict(allowed=allowed,generation=revision)),
                                   "synthetic",phase="final" if revision==1 else "edited",
                                   coverage="covered",threads=(thread,))
            async def write(revision,allowed):
                ctrl=control(revision,allowed)
                await g.inbox.receive(ctrl)
                grant_head[0]=j.get("inbox",ctrl.id).ref
            await write(1,True)
            board=g.compiler.workspace
            await board.update(reader=thread);await board.drain()
            cid,=[i for i in j.get("cursor","board").data["selected"]
                  if j.get("workspace",i).data["content"]["kind"]==KIND]
            row=j.get("workspace",cid)
            observed=[]
            async def pending(pkt,activity,wire):
                pre=board.alive(row,cid),g.valid(pkt.envelope,allow_pending=True)
                await write(2,False)
                revoked=board.alive(row,cid),g.valid(pkt.envelope,allow_pending=True)
                await write(3,True)
                regranted=board.alive(row,cid),g.valid(pkt.envelope,allow_pending=True)
                observed.append((pre,revoked,regranted))
                return "Synthetic result"
            p.respond=pending
            result=await g.submit(invoke(thread,preferred_backend="codex"))
            self.assertEqual(len(observed),1)
            self.assertEqual(observed[0],((True,True),(False,False),(True,True)))
            self.assertTrue(result.usable)
            print("REGRANT_NEGATIVE pre/revoke/regrant:",observed[0],
                  "result_usable=",result.usable)
            self.assertFalse(j.items("action"))
        self.drive(run,**opts)
