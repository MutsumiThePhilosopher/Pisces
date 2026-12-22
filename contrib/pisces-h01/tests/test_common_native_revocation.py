"""Actual common projection pointer expiry at effect boundary (synthetic only)."""
from continuity_fixture import AsyncCase,Provider,invoke
from pisces_h01 import library
from pisces_h01.codec import canonical,hashed
from pisces_h01.continuity.journal import Journal,replay
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import image_impression_sources
from pisces_h01.runtime import session
import test_managed_direct as direct
from test_workspace import continuity

class NativeRevocation(AsyncCase):
    setUp=direct.Direct.setUp
    post=direct.Direct.post

    def gap(self,cue):
        for i in range(22):
            self.native.append("thought",source="monolith",content=f"Neutral interim work {i}.")
        self.native.append("thought",source="monolith",content="A renewed question "+cue)
        return self.native.rows("thought")[-1]["step_id"]

    def opts(self,paired=False):
        flash=Backend("deepseek","deepseek-flash","text",6,("synthetic",),max_output=1024)
        return dict(calls=12,receive=1024,extra=(Provider(flash),),duration=300000,paired_dm=paired,
                  scheduling=Scheduling(image_cognition=True,image_recall=paired,common_projection=True,shared_mind=paired),
                  options=dict(workspace=True,common_attention=True))

    def test_revoked_reading_edition_rejected_at_actual_provider_boundary(self):
        cue="salamander"
        book="Synthetic earlier reading about a "+cue+"."
        draft=self.native.id/"library/draft.md"
        draft.unlink()
        with session(self.control) as r:
            r.drain();library.offer(r,book,[],1)
        self.native.append("shell-output",stdout=canonical(library.page(book,"1")),exit=0)
        source=self.native.rows("shell-output")[-1]["step_id"]
        trigger=self.gap(cue)
        async def run(j,tid,g,p):
            seen=[]
            async def mutate(pkt,activity,wire):
                raw=[x for x in continuity(wire).get("image_workspace",[]) if x["kind"]=="association"]
                self.assertEqual(len(raw),1,raw)
                self.assertEqual(raw[0]["body"]["source_refs"],[source,trigger])
                self.assertEqual(raw[0]["body"]["edition_version"],library.digest(book))
                seen.append(pkt)
                draft.write_text("Unverified replacement")
                self.assertFalse(g.valid(pkt.envelope,allow_pending=True))
                return "No effect authorized"
            p.respond=mutate
            first=await g.submit(invoke(tid,preferred_backend="codex"))
            self.assertEqual(len(seen),1)
            self.assertFalse(first.usable)
            self.assertFalse(g.valid(seen[0].envelope))
            self.assertNotIn(source,image_impression_sources(j,j.get("unit",first.id).data))
            draft.write_text(book)
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,**self.opts())

    def test_paired_binding_change_revokes_native_common_pointer(self):
        import asyncio
        from pisces_h01.continuity.direct import Paired
        from pisces_h01.continuity.native import Host
        from sandbox.period_echo import verified_pair
        async def run():
            async with self.env(**self.opts(True)) as (j,tid,g,p):
                needle="petrelarch"
                async def respond(pkt,activity,wire):
                    return "NO_REPLY" if pkt.envelope["role"]=="responder" else "fixture"
                p.respond=respond
                async with Host(g,self.native) as h:
                    dm=Paired(h,self.store,self.start)
                    ident=self.post("Older private paired "+needle)
                    await dm.poll();await dm.respond()
                    source=j.get("reply",ident).data["incoming"]
                    self.assertEqual(j.get("reply",ident).data["state"],"no_reply")
                    trigger=self.gap(needle)
            # Separate newly authorized owner from the earlier responder's
            # first-reply/session fences. Use actual retained signed history.
            async with self.env(journal=Journal(self.control),**self.opts(True)) as (j,tid,g,p):
                with self.store.locked():
                    binding=verified_pair(self.store,j.instance,self.store.verify()["binding"])
                g.compiler.pair_digest=binding
                from pisces_h01.continuity import association
                self.assertTrue(association.bound_current(j,source,binding))
                board=g.compiler.workspace
                await board.update(reader=tid)
                elected=[j.get("workspace",i).data["content"] for i in j.get("cursor","board").data["selected"]]
                self.assertTrue(any(c["kind"]=="association" and c["refs"]==[source,trigger] for c in elected),elected)
                seen=[]
                async def revoke(pkt,activity,wire):
                    raw=[x for x in continuity(wire).get("image_workspace",[]) if x["kind"]=="association"]
                    self.assertEqual(len(raw),1,raw)
                    self.assertEqual(raw[0]["body"]["source_refs"],[source,trigger])
                    self.assertNotIn("Older private paired",canonical(raw))
                    seen.append(pkt)
                    g.compiler.pair_digest=hashed("other binding")
                    self.assertFalse(g.valid(pkt.envelope,allow_pending=True))
                    return "No effect authorized"
                p.respond=revoke
                out=await g.submit(invoke(tid,preferred_backend="codex"))
                self.assertEqual(len(seen),1,(out.receipt.reason,len(p.calls),elected))
                self.assertFalse(out.usable)
                self.assertNotIn(source,image_impression_sources(j,j.get("unit",out.id).data))
                g.compiler.pair_digest=binding
        asyncio.run(asyncio.wait_for(run(),180))
