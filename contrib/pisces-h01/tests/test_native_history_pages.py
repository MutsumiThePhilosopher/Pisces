"""Offline native source pages, actual worktree and sole Gateway pointer."""
import asyncio,tempfile
from pathlib import Path
from unittest.mock import patch
from continuity_fixture import AsyncCase, invoke
from pisces_h01 import library
from pisces_h01.codec import canonical,hashed
from pisces_h01.config import write_private
from pisces_h01.continuity.actions import Broker,Job
from pisces_h01.continuity.journal import Journal,replay,uuid4
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from pisces_h01.runtime import session
import test_managed_direct as fixture
from test_workspace import continuity

class NativeHistoryPages(AsyncCase):
    setUp=fixture.Direct.setUp
    post=fixture.Direct.post

    async def job(self,j,g,tid):
        result=await g.submit(invoke(tid))
        self.assertTrue(result.usable,result.receipt.reason)
        return Job(Broker(g,self.native),uuid4(),j.get("unit",result.id).data,uuid4(),None)

    async def lookup(self,job,source,**kw):
        return await job.job_tool(dict(type="job",op="experience",data=dict(kind="native",source=source,**kw)))

    def test_raw_trajectory_and_verified_reading_older_than_native_windows(self):
        n=self.native
        marker="cormorant"
        n.append("thought",source="monolith",content="Historical observation "+marker)
        old=n.rows("thought")[-1]["step_id"]
        for i in range(16):
            n.append("thought",source="monolith",content=f"Neutral notebook {i}")
        book="Synthetic old book about salamanders and coastal reading."
        (n.id/"library/draft.md").unlink()
        with session(self.control) as r:
            r.drain();library.offer(r,book,[],1)
        n.append("shell-output",stdout=canonical(library.page(book,"1")),exit=0)
        source=n.rows("shell-output")[-1]["step_id"]
        n.append("shell-output",stdout=canonical(library.page(book+" false","1")),exit=0)
        forged=n.rows("shell-output")[-1]["step_id"]
        for i in range(26):
            n.append("shell-output",stdout="Noise",exit=0)
        async def run(j,tid,g,p):
            g.compiler.pair_digest=hashed("paired-user")
            job=await self.job(j,g,tid)
            first=await self.lookup(job,"trajectory",query=marker)
            self.assertFalse(first["records"])
            answer=await job.job_tool(dict(type="job",op="experience",data=first["next"]))
            self.assertEqual([r["step"] for r in answer["records"]],[old])
            self.assertEqual(answer["records"][0]["revision_status"],"historical_native_observation")
            first=await self.lookup(job,"reading",query="salamanders")
            self.assertFalse(first["records"])
            answer=await job.job_tool(dict(type="job",op="experience",data=first["next"]))
            self.assertEqual([r["step"] for r in answer["records"]],[source],answer)
            self.assertEqual(answer["records"][0]["revision_status"],"historical_echo_current_edition")
            from pisces_h01.continuity import association
            version=answer["records"][0]["edition_version"]
            self.assertTrue(association.page_current(j,version))
            (n.id/"library/draft.md").write_text("Tampered current book")
            self.assertFalse(association.page_current(j,version))
            (n.id/"library/draft.md").write_text(book)
            self.assertTrue(association.page_current(j,version))
            self.assertNotIn(forged,job.refs)
            self.assertIn(old,job.refs);self.assertIn(source,job.refs)
            self.assertFalse(job.recalled_experiences,"raw sources must not become impression references")
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,paired_dm=True)

    def test_current_mem_and_file_pages_version_change_and_signed_write(self):
        from pisces_h01.continuity.native_recall import TEXT
        from pisces_h01.continuity.stage import Stage
        mem=self.native.id/"memories"/"a000long.md"
        work=self.native.work/"a000long.md"
        write_private(mem,("ordinary "*100+"zinc capstone").encode())
        write_private(work,("ordinary "*100+"copper capstone").encode())
        async def run(j,tid,g,p):
            g.compiler.pair_digest=hashed("paired-user")
            job=await self.job(j,g,tid)
            instruction=continuity(p.calls[-1][1])["orientation"]["conversation"]
            self.assertIn("kind:native",instruction)
            self.assertIn("writing_history",instruction)
            self.assertIn("not factual citations",instruction)
            for source,marker,file in [("memory","zinc",mem),("writing","copper",work)]:
                first=await self.lookup(job,source,query=marker)
                self.assertEqual(first["records"],[],first)
                self.assertEqual(first["next"]["offset"],TEXT)
                page=await job.job_tool(dict(type="job",op="experience",data=first["next"]))
                self.assertEqual(len(page["records"]),1,page)
                self.assertIn(marker,page["records"][0]["text"])
                self.assertEqual(page["records"][0]["revision_status"],"current_material_only")
                file.write_text("Changed ordinary file.")
                stale=await job.job_tool(dict(type="job",op="experience",data=first["next"]))
                self.assertEqual(stale["revision_status"],"version_changed")
                self.assertEqual(stale["records"],[])
            # Real Stage publish + signed terminal receipt fixture (not Bash).
            with tempfile.TemporaryDirectory() as td:
                root=Path(td)/"stage";root.mkdir()
                stage=Stage(self.control,self.native.repo,root)
                (root/"workdir"/"signed-note.md").write_text("Recorded silver note in the work folder.")
                plans=stage.compare();stage.validate(plans)
                published=[stage.publish(plan,job.check) for plan in plans]
            action=uuid4()
            receipt=await job.b.record(action,"finished",request=job.u["request"],thread=tid,
                 role="monolith",rc=0,result=hashed("actual stage publication"),capability="staged_local",
                 effects=[dict(operation="publish")],published=published)
            record=await self.lookup(job,"writing_history",query="silver")
            self.assertEqual([r["step"] for r in record["records"]],[receipt],record)
            self.assertEqual(record["records"][0]["revision_status"],"historical_write_current_version_verified")
            (self.native.work/"signed-note.md").write_text("Replacement version")
            unfiltered=await self.lookup(job,"writing_history")
            self.assertEqual(unfiltered["records"][0]["revision_status"],"historical_write_version_unavailable")
            self.assertNotIn("Recorded silver",canonical(unfiltered))
            self.assertFalse(job.recalled_experiences)
            restored=replay(self.control)
            self.assertEqual(restored.checksum(),j.checksum())
            self.assertEqual(restored.intent_index.history.writes,j.intent_index.history.writes)
        self.drive(run,paired_dm=True)

    def test_old_native_pointer_uses_bounded_progressive_association(self):
        n=self.native;needle="salmandercue"
        n.append("thought",source="monolith",content="Prior unique "+needle+" and concealed detail.")
        source=n.rows("thought")[-1]["step_id"]
        for i in range(28):
            n.append("thought",source="monolith",content=f"Earlier inventory {i}")
        for i in range(22):
            n.append("thought",source="monolith",content=f"Different repeated observation {i}")
        n.append("thought",source="monolith",content="New question about "+needle)
        trigger=n.rows("thought")[-1]["step_id"]
        async def run(j,tid,g,p):
            from pisces_h01.continuity import association
            with session(j.control,now=j.clock) as r:
                r.drain()
                recent=list(r.db.execute("SELECT seq FROM steps WHERE branch=? AND visible AND kind IN ('thought','observation','action','final','shell-output','message') ORDER BY seq DESC LIMIT 20",(r.control.root,)))
                bounded=list(association.prior(r,g,recent[-1]["seq"]))
                self.assertNotIn(source,[x[1] for x in bounded])
            w=g.compiler.workspace
            await w.update(reader=tid)
            # One ordinary board turn advances the old-page cursor.
            await w.update(reader=tid)
            chosen=[j.get("workspace",i).data["content"] for i in j.get("cursor","board").data["selected"]]
            print("raw pointer selected",[(x["kind"],x["refs"]) for x in chosen],"pages",w.association_pages,flush=True)
            self.assertTrue(any(x["kind"]=="association" and x["refs"]==[source,trigger] for x in chosen),chosen)
            out=await g.submit(invoke(tid))
            self.assertTrue(out.usable)
            cards=[x["value"] for x in continuity(p.calls[-1][1]).get("broadcast",[]) if x["value"]["kind"]=="association"]
            self.assertTrue(any(c["refs"]==[source,trigger] and c["data"]["local"]=="traj show "+source for c in cards),cards)
            self.assertNotIn("concealed detail",canonical(cards))
            self.assertNotIn(needle,canonical(cards))
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,options=dict(workspace=True),scheduling=Scheduling(background=3))

    def test_conversation_explicit_keyset_binding_and_prior_expiry(self):
        from pisces_h01.continuity.direct import Paired
        from pisces_h01.continuity.native import Host
        from sandbox.period_echo import verified_pair
        async def run():
            async with self.env(paired_dm=True,calls=60,duration=600000,receive=1024,
                    options=dict(workspace=True)) as (j,tid,g,p):
                async def respond(pkt,activity,q):
                    return "NO_REPLY" if pkt.envelope["role"]=="responder" else "fixture"
                p.respond=respond
                async with Host(g,self.native) as h:
                    dm=Paired(h,self.store,self.start)
                    ident=self.post("Earlier important velvet reminiscence")
                    await dm.poll();await dm.respond()
                    old=j.get("reply",ident).data["incoming"]
                    for i in range(13):
                        newer=self.post(f"Unrelated current ordinary message {i}")
                        await dm.poll();await dm.respond()
                        self.assertEqual(j.get("reply",newer).data["state"],"no_reply")
                    print("paired history prepared",len(j.items("reply")),g.ledger.remaining(),flush=True)
            async with self.env(journal=Journal(self.control),paired_dm=True,calls=8,duration=600000,
                                receive=1024,options=dict(workspace=True)) as (j,tid,g,p):
                with self.store.locked():
                    binding=verified_pair(self.store,j.instance,self.store.verify()["binding"])
                g.compiler.pair_digest=binding
                job=await self.job(j,g,tid)
                first=await self.lookup(job,"conversation",query="velvet")
                self.assertFalse(first["records"],first)
                second=await job.job_tool(dict(type="job",op="experience",data=first["next"]))
                self.assertEqual([x["step"] for x in second["records"]],[old],second)
                self.assertEqual(second["records"][0]["revision_status"],"historical_live_paired_source")
                # Wrong binding cannot be smuggled through a native Job.
                # Test trusted lookup independently at the same source fence.
                from pisces_h01.continuity.native_recall import native
                from pisces_h01.continuity import association
                self.assertTrue(association.bound_current(j,old,binding))
                g.compiler.pair_digest=hashed("wrong pairing")
                self.assertFalse(association.bound_current(j,old,g.compiler.pair_digest))
                denied,_=native(g,g.grant.backends["codex"],dict(kind="native",source="conversation",query="velvet"))
                self.assertFalse(denied["records"])
                self.assertFalse(job.recalled_experiences)
        asyncio.run(asyncio.wait_for(run(),420))
