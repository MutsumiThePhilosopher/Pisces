"""Strict synthetic signed review generation and actual native epoch restart."""
import asyncio
from dataclasses import replace
from continuity_fixture import AsyncCase,invoke,Provider
from pisces_h01.codec import canonical,hashed
from pisces_h01.continuity.care_candidate import CareReview,KIND,authority_coordinate,REVIEW_SOURCE
from pisces_h01.continuity.journal import Journal,replay
from pisces_h01.continuity.inbox import Observation
from test_workspace import continuity
from .native_projection import TypedSample,SOURCE,encode_sample
from . import test_native_workspace_path as fixtures

class ReviewGeneration(AsyncCase):
    settings={"identity_scope":"informed_test"}
    opts=fixtures.NativeWorkspaceBoundary.opts

    def test_pending_revoke_regrant_and_cold_owner_epoch(self):
        reviews=[]
        def opts():
            x=self.opts()
            x["options"].update(care_reviews=lambda:tuple(reviews),care_review_epoch=True)
            return x
        def current_card(j):
            return [(i,j.get("workspace",i)) for i in j.get("cursor","board").data["selected"]
                    if j.get("workspace",i).data["content"]["kind"]==KIND]
        async def grant(j,g,r,revision,allowed):
            segment,resource=authority_coordinate(r.thread,r.subject,r.scope,r.goal)
            data=dict(schema="pisces.care.synthetic-review/1",grant=j.grant,epoch=j.epoch,
                      thread=r.thread,subject=r.subject,scope=r.scope,goal=r.goal,
                      allowed=allowed,generation=revision)
            raw=Observation(REVIEW_SOURCE,segment,revision,self.clock(),canonical(data),
                            "synthetic",phase="final" if revision==1 else "edited",
                            coverage="covered",threads=(r.thread,),effects=(resource,))
            await g.inbox.receive(raw)
            return replace(r,authority_ref=j.get("inbox",raw.id).ref)
        async def run():
            async with self.env(**opts()) as (j,thread,g,p):
                sample=TypedSample("fixture-owner","care-scope","draft",None)
                content=encode_sample(sample)
                raw=Observation(SOURCE,"care.subject",1,self.clock(),content,"synthetic",
                                phase="final",coverage="covered",threads=(thread,))
                await g.inbox.receive(raw)
                ref=j.get("inbox",raw.id).ref
                r=CareReview(thread,sample.subject,sample.scope,"Check draft",(ref,),
                            (hashed(content),),1,self.clock()+100000)
                first=await grant(j,g,r,1,True)
                reviews[:]=[first]
                board=g.compiler.workspace
                await board.update(reader=thread);await board.drain()
                (cid,row),=current_card(j)
                self.assertTrue(board.alive(row,cid))
                ok=await g.submit(invoke(thread,preferred_backend="codex"))
                self.assertTrue(ok.usable)
                pkt0,wire0=p.calls[-1]
                self.assertNotIn("pisces.care.synthetic-review/1",str(wire0))
                self.assertNotIn(first.authority_ref,str(wire0))
                self.assertTrue(g.valid(pkt0.envelope))
                observed=[]
                async def pending(pkt,activity,wire):
                    cards=continuity(wire)["image_workspace"]
                    c,=[c for c in cards if c["kind"]==KIND]
                    self.assertNotIn(first.authority_ref,c["body"]["source_refs"])
                    self.assertNotIn("pisces.care.synthetic-review/1",str(wire))
                    self.assertTrue(g.valid(pkt.envelope,allow_pending=True))
                    await grant(j,g,first,2,False)
                    self.assertFalse(board.alive(row,cid))
                    self.assertFalse(g.valid(pkt.envelope,allow_pending=True))
                    latest=await grant(j,g,first,3,True)
                    reviews[:]=[latest]
                    self.assertFalse(board.alive(row,cid))
                    self.assertFalse(g.valid(pkt.envelope,allow_pending=True))
                    observed.append(pkt)
                    return "Synthetic result cannot reuse old grant"
                p.respond=pending
                result=await g.submit(invoke(thread,preferred_backend="codex"))
                self.assertEqual(len(observed),1)
                self.assertFalse(result.usable)
                self.assertFalse(g.valid(observed[0].envelope))
                p.respond=None
                await board.update(reader=thread);await board.drain()
                (new_id,new_row),=current_card(j)
                self.assertNotEqual(cid,new_id)
                self.assertTrue(board.alive(new_row,new_id))
                fresh=await g.submit(invoke(thread,preferred_backend="codex"))
                self.assertTrue(fresh.usable)
                last=p.calls[-1][0]
                old_grant,old_epoch=j.grant,j.epoch
                self.assertFalse(j.items("action"))
            # A completely new Journal/owner/Grant/Gateway. Prior host review is
            # still supplied, but its old signed epoch cannot authorize a card.
            async with self.env(**opts()) as (j,_,g,p):
                self.assertGreater(j.epoch,old_epoch)
                self.assertNotEqual(j.grant,old_grant)
                board=g.compiler.workspace
                await board.update(reader=thread);await board.drain()
                self.assertFalse(current_card(j))
                self.assertFalse(g.valid(last.envelope))
                latest=await grant(j,g,reviews[0],4,True)
                reviews[:]=[latest]
                await board.update(reader=thread);await board.drain()
                (cid2,row2),=current_card(j)
                self.assertNotEqual(new_id,cid2)
                self.assertTrue(board.alive(row2,cid2))
                fresh=await g.submit(invoke(thread,preferred_backend="codex"))
                self.assertTrue(fresh.usable)
                self.assertFalse(j.items("action"))
                self.assertFalse(g.ledger.pending())
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        asyncio.run(asyncio.wait_for(run(),90))
