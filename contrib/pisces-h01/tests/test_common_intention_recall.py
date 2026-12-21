"""Typed remembered unfinished intentions enter the sole common board."""
from unittest.mock import patch
from dataclasses import replace
from continuity_fixture import AsyncCase,Provider,invoke,message
from pisces_h01.codec import canonical
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads,image_recall_live,image_impression_sources
from test_workspace import continuity

OPTS=dict(calls=12,receive=1024,
    extra=(Provider(Backend("deepseek","deepseek-flash","text",6,("synthetic",),max_output=1024)),),
    scheduling=Scheduling(image_cognition=True,image_recall=True),
    options=dict(workspace=True,common_attention=True))

class CommonIntentionRecall(AsyncCase):
    def test_current_intention_recall_from_addressed_inbox_not_citable(self):
        async def run(j,_,g,p):
            ts=Threads(j)
            source=ts.open("Remaining reading",delta={"goal":"Investigate gambrel tides",
                "next_action":"Compare gambrel readings","questions":["What changed in gambrel tide?"]})
            ts.transition(source,1,"dormant","saved plan")
            t,w=ts.get(source)
            archive=ts.open("Old",delta={"goal":"gambrel old","next_action":"gambrel stale"})
            ts.transition(archive,1,"archived","finished")
            blank=ts.open("gambrel incidental title")
            private=ts.open("Restricted",delta={"goal":"gambrel secret","next_action":"gambrel private"},domains=("private",))
            a=ts.open()
            b=ts.open()
            obs=message(a,1,"gambrel")
            await g.inbox.receive(obs)
            called=[]
            def encoder(texts):
                called.extend(texts)
                return [(1.,0.) if "gambrel" in x else (0.,1.) for x in texts]
            g.image_cognition.memory_encoder=encoder
            gathered=([],"normal",8,12000,[],0)
            board=g.compiler.workspace
            with patch.object(board,"_collect",return_value=gathered):
                out=await g.submit(invoke(a,preferred_backend="codex"))
                self.assertTrue(out.usable)
                pkt,wire=p.calls[-1]
                hits=[x for x in continuity(wire).get("image_workspace",[]) if x["kind"]=="recall"]
                hit,=hits
                seed=hit["body"]["seed"]
                self.assertEqual(seed["kind"],"intention")
                self.assertEqual(seed["ref"],w.ref)
                self.assertEqual(seed["thread_ref"],t.ref)
                self.assertIn("goal: Investigate gambrel tides",seed["excerpt"])
                self.assertIn("questions: What changed",seed["excerpt"])
                self.assertIn("next_action: Compare",seed["excerpt"])
                part,=[x for x in pkt.manifest["included"] if x["kind"]=="image_workspace"]
                self.assertEqual(part["recall_intentions"],{w.ref:t.ref})
                self.assertNotIn(w.ref,part["recalls"])
                self.assertNotIn(w.ref,image_impression_sources(j,j.get("unit",out.id).data))
                self.assertIn(w.ref,part["refs"]);self.assertIn(t.ref,part["refs"])
                self.assertFalse(any("secret" in x or "stale" in x for x in called))
                self.assertNotIn("image_recall_citations",continuity(wire))
                self.assertTrue(image_recall_live(j,part["domains"],part["recall_sources"],part["recall_claims"],part["recall_intentions"]))
                from pisces_h01.continuity.providers.deep_history import Transcript
                from sandbox.period_sources import references
                history=Transcript("synthetic",0,False,tuple(part["domains"]),0,
                    recall_sources=part["recall_sources"],recall_claims=part["recall_claims"],
                    recall_intentions=part["recall_intentions"])
                self.assertTrue(history.recall_live(j))
                self.assertEqual(references(history)["intentions"],{w.ref:t.ref})
                # No query owner authorization propagates to unrelated blank thread.
                other=await g.submit(invoke(b,preferred_backend="deepseek"))
                self.assertTrue(other.usable)
                peer=g.providers["deepseek"]
                self.assertFalse(any(x["kind"]=="recall" for x in continuity(peer.calls[-1][1]).get("image_workspace",[])))
                # A lifecycle-only archived transition does not change workset ref,
                # but invalidates this typed intention and any warm history binding.
                ts.transition(source,t.version,"archived","finished")
                self.assertEqual(ts.get(source)[1].ref,w.ref)
                self.assertFalse(image_recall_live(j,part["domains"],part["recall_sources"],part["recall_claims"],part["recall_intentions"]))
                self.assertFalse(history.recall_live(j))
                await board.update()
                again=await g.submit(invoke(a,preferred_backend="codex"))
                self.assertTrue(again.usable)
                self.assertFalse(any(x["kind"]=="recall" and x["body"]["seed"]["ref"]==w.ref for x in continuity(p.calls[-1][1]).get("image_workspace",[])))
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,**OPTS)

    def test_clear_and_inbox_edit_withdraw_typed_recall(self):
        async def run(j,_,g,p):
            ts=Threads(j)
            source=ts.open("Archive",delta={"goal":"Check gambrel","next_action":"gambrel followup","questions":["gambrel?"]})
            ts.transition(source,1,"dormant","saved")
            first=ts.get(source)[1].ref
            target=ts.open()
            obs=message(target,2,"gambrel")
            await g.inbox.receive(obs)
            board=g.compiler.workspace;gathered=([],"normal",8,12000,[],0)
            with patch.object(board,"_collect",return_value=gathered):
                # Edit signed query head while old packet is in flight.
                async def edit(pkt,*_):
                    await g.inbox.receive(replace(obs,revision=2,phase="edited",content="unrelated phoneme"))
                    return "Old intention"
                p.respond=edit
                result=await g.submit(invoke(target,preferred_backend="codex"))
                self.assertFalse(result.usable)
                p.respond=None
                await board.update()
                new=await g.submit(invoke(target,preferred_backend="codex"))
                self.assertTrue(new.usable)
                self.assertFalse(any(x["kind"]=="recall" and x["body"]["seed"]["ref"]==first for x in continuity(p.calls[-1][1]).get("image_workspace",[])))
                # Deleted current head and a partial-only addressed message cannot query.
                await g.inbox.receive(replace(obs,revision=3,phase="deleted"))
                await g.inbox.receive(message(target,3,"gambrel",phase="partial"))
                other=ts.open()
                await g.inbox.receive(message(other,4,"gambrel"))
                await board.update()
                deleted=await g.submit(invoke(target,preferred_backend="codex"))
                self.assertTrue(deleted.usable)
                self.assertFalse(any(x["kind"]=="recall" and x["body"]["seed"]["ref"]==first for x in continuity(p.calls[-1][1]).get("image_workspace",[])))
                # Clear explicit unfinished fields, even if name remains.
                t,_=ts.get(source)
                ts.revise(source,t.version,{"goal":None,"next_action":None,"questions":[],"open":[],"continuations":[]})
                await g.inbox.receive(message(target,5,"gambrel"))
                await board.update()
                last=await g.submit(invoke(target,preferred_backend="codex"))
                self.assertTrue(last.usable)
                self.assertFalse(any(x["kind"]=="recall" and x["body"]["seed"]["kind"]=="intention" for x in continuity(p.calls[-1][1]).get("image_workspace",[])))
        self.drive(run,**OPTS)

    def test_shared_typed_limit_includes_boundary_and_excludes_explicit_overflow(self):
        from pisces_h01.continuity.cognition_memory import MAX_RECORDS,MAX_PAGES
        async def run(j,_,g,p):
            ts=Threads(j)
            source=ts.open("Stored",delta={"goal":"rare intention cue","next_action":"rare intention cue followup"})
            ref=ts.get(source)[1].ref
            for i in range((MAX_RECORDS*MAX_PAGES-2)//2):
                ts.open("Other",delta={"note":f"ordinary evidence {i}","next_action":f"unrelated plan {i}"})
            ts.open("Extra",delta={"note":"ordinary note"})
            for i in range(3):ts.open("Blank title")
            # Goal without explicit unfinished marker, archived, and private: no slot.
            ts.open("Bare",delta={"goal":"rare intention cue title only"})
            old=ts.open("Archived",delta={"next_action":"rare intention cue archive"})
            ts.transition(old,1,"archived","finished")
            ts.open("Private",delta={"next_action":"rare intention cue private"},domains=("private",))
            batches=[]
            def encoder(texts):
                batches.append(tuple(texts))
                return [(1.,0.) if "rare intention cue" in x else (0.,1.) for x in texts]
            g.image_cognition.memory_encoder=encoder
            hits=g.image_cognition._memory({"synthetic"},"rare intention cue",include_intentions=True)
            self.assertEqual([x["seed"]["ref"] for x in hits],[ref])
            self.assertEqual([len(x) for x in batches],[MAX_RECORDS+1]*MAX_PAGES)
            self.assertFalse(any("private" in x or "archive" in x or "title only" in x for batch in batches for x in batch))
            batches.clear()
            ts.open("One more",delta={"note":"ordinary overflow"})
            hits=g.image_cognition._memory({"synthetic"},"rare intention cue",include_intentions=True)
            self.assertFalse(hits)
            self.assertEqual([len(x) for x in batches],[MAX_RECORDS+1]*MAX_PAGES)
        self.drive(run,**OPTS)

    def test_signed_keep_receipt_survives_owner_reopen_and_never_grants_citation(self):
        import asyncio
        from pisces_h01.codec import Rejected
        from pisces_h01.continuity.actions import Broker,Job
        from pisces_h01.continuity.journal import Journal,uuid4
        async def run():
            def opts():
                return dict(OPTS,extra=(Provider(Backend("deepseek","deepseek-flash","text",6,("synthetic",),max_output=1024)),))
            gathered=([],"normal",8,12000,[],0)
            async with self.env(**opts()) as (j,_,g,p):
                ts=Threads(j)
                source=ts.open("Prior reading")
                with patch.object(g.compiler.workspace,"_collect",return_value=gathered):
                    first=await g.submit(invoke(source))
                self.assertTrue(first.usable)
                u=j.get("unit",first.id).data
                broker=Broker(g,self.native)
                action=uuid4()
                job=Job(broker,action,u,uuid4(),None)
                saved={"goal":"Evaluate harbor salinity","questions":["Which water observation was missing?"],
                       "next_action":"Read the next salinity measurement"}
                proposal=await job.job_tool(dict(type="job",op="keep",data=saved))
                self.assertFalse(proposal["committed"])
                receipt=await broker.record(action,"finished",request=first.id,thread=source,rc=0)
                ref=ts.revise(source,ts.get(source)[0].version,job.delta,unit=first.id,receipts=[receipt])
                self.assertEqual(ts.get(source)[0].data["goal"],saved["goal"])
                ts.transition(source,ts.get(source)[0].version,"dormant","saved explicit intention")
                owner=j.epoch
            async with self.env(journal=Journal(self.control),**opts()) as (j,_,g,p):
                self.assertGreater(j.epoch,owner)
                ts=Threads(j)
                reader=ts.open("海水含盐量")
                def encoder(texts):
                    return [(1.,0.) if ("海水含盐量" in x or "salinity" in x) else (0.,1.) for x in texts]
                g.image_cognition.memory_encoder=encoder
                with patch.object(g.compiler.workspace,"_collect",return_value=gathered):
                    result=await g.submit(invoke(reader))
                self.assertTrue(result.usable)
                hit,=[x for x in continuity(p.calls[-1][1])["image_workspace"] if x["kind"]=="recall"]
                self.assertEqual(hit["body"]["seed"]["ref"],ref)
                self.assertEqual(hit["body"]["seed"]["kind"],"intention")
                unit=j.get("unit",result.id).data
                self.assertNotIn(ref,image_impression_sources(j,unit))
                broker=Broker(g,self.native)
                receipt=await broker.record(uuid4(),"finished",request=result.id,thread=reader,rc=0)
                claim={"cue":"salinity","statement":"A fact inferred from intention","assessment":"tentative","supports":[ref],"challenges":[]}
                with self.assertRaisesRegex(Rejected,"impression_unseen"):
                    ts.revise(reader,ts.get(reader)[0].version,{"impression":claim},unit=result.id,receipts=[receipt])
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        asyncio.run(asyncio.wait_for(run(),90))
