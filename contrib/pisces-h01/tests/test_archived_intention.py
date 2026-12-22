"""Signed-history fixture through native Job API; no external provider."""
import asyncio
import json
from dataclasses import replace
from unittest.mock import patch

from continuity_fixture import AsyncCase, invoke
from pisces_h01.codec import Rejected, hashed
from pisces_h01.continuity.actions import Broker, Job
from pisces_h01.continuity.journal import Journal, View, change, replay, uuid4
from pisces_h01.continuity.threads import Threads
import test_managed_direct as base


class ArchivedIntention(AsyncCase):
    setUp=base.Direct.setUp

    async def job(self,j,g,tid):
        result=await g.submit(invoke(tid))
        self.assertTrue(result.usable)
        return Job(Broker(g,self.native),uuid4(),j.get("unit",result.id).data,uuid4(),None)

    async def keep(self,j,g,tid,delta):
        job=await self.job(j,g,tid)
        out=await job.job_tool(dict(type="job",op="keep",data=delta))
        self.assertFalse(out["committed"])
        ts=Threads(j)
        rev=ts.get(tid)[0].version
        receipt=await job.b.record(job.id,"finished",request=job.u["request"],thread=tid,rc=0)
        return ts.revise(tid,rev,job.delta,unit=job.u["request"],receipts=[receipt])

    async def lookup(self,job,**data):
        return await job.job_tool(dict(type="job",op="experience",data=dict(kind="intention",**data)))

    def test_signed_saved_past_revision_clear_archive_and_restart(self):
        async def run():
            async with self.env(paired_dm=True) as (j,_,g,p):
                g.compiler.pair_digest=hashed("paired-user")
                ts=Threads(j)
                t=ts.open("Attention study")
                first=await self.keep(j,g,t,dict(goal="Compare the attention experiments",next_action="Inspect the method",questions=["What did the interruption change?"],note="A factual note"))
                second=await self.keep(j,g,t,dict(goal="Re-evaluate working memory",questions=[]))
                third=await self.keep(j,g,t,dict(goal=None,next_action=None))
                revision=ts.get(t)[0].version
                ts.transition(t,revision,"archived","Completed work")
                epoch=j.epoch
                seq=j.events[first]["seq"]
            async with self.env(journal=Journal(self.control),paired_dm=True) as (j,tid,g,p):
                self.assertGreater(j.epoch,epoch)
                g.compiler.pair_digest=hashed("paired-user")
                job=await self.job(j,g,tid)
                previous=Threads(j).get(tid)
                result=await self.lookup(job,thread=t,as_of=seq+1)
                row,=result["revisions"]
                self.assertEqual(row["step"],first)
                self.assertEqual(row["fields"]["goal"],dict(value="Compare the attention experiments",source=first,source_sequence=seq,source_kind="signed_unit_receipt_commit",current="cleared"))
                self.assertEqual(row["current_state"],"archived")
                self.assertEqual(row["state_at_snapshot"],"runnable")
                self.assertEqual(row["state_as_of"],"runnable")
                self.assertFalse(row["current_recorded_intent"])
                self.assertEqual(row["status"],"historical")
                self.assertEqual(row["note_source"],"kept")
                self.assertNotIn("note",row["fields"])
                page=await self.lookup(job,thread=t,limit=1)
                latest,=page["revisions"]
                self.assertEqual(latest["step"],third)
                self.assertEqual(latest["state_as_of"],"archived")
                self.assertEqual(latest["status"],"historical")
                self.assertIsNone(latest["fields"]["goal"]["value"])
                self.assertEqual(latest["fields"]["goal"]["source"],third)
                with self.assertRaisesRegex(Rejected,"history_cursor"):
                    await job.job_tool(dict(type="job",op="experience",data=dict(page["next"],query="tampered")))
                next_page=await job.job_tool(dict(type="job",op="experience",data=page["next"]))
                mid,=next_page["revisions"]
                self.assertEqual(mid["step"],second)
                self.assertEqual(mid["fields"]["next_action"]["source"],first)
                self.assertEqual(job.recalled_experiences,set())
                self.assertEqual(Threads(j).get(tid),previous)
                self.assertFalse(job.delta)
                with self.assertRaisesRegex(Rejected,"impression_unseen"):
                    Threads(j).revise(tid,previous[0].version,dict(impression=dict(cue="attention",statement="An old plan proves a fact",assessment="tentative",supports=[first],challenges=[])),impression_refs=job.recalled_experiences)
                with patch.object(View,"detail",side_effect=AssertionError("replay opened detail again")):
                    rebuilt=replay(self.control)
                self.assertEqual(rebuilt.checksum(),j.checksum())
                self.assertEqual(rebuilt.intent_index.seqs,j.intent_index.seqs)
                self.assertEqual(rebuilt.intent_index.by_seq,j.intent_index.by_seq)
        asyncio.run(asyncio.wait_for(run(),90))

    def test_narrow_scope_and_tampered_coordinate_fail_before_details(self):
        async def run(j,tid,g,p):
            g.compiler.pair_digest=hashed("paired-user")
            ts=Threads(j)
            source=ts.open("Ordinary",delta={"goal":"visible once"})
            old=ts.get(source)[1].ref
            secret=ts.open("private marker",delta={"goal":"hidden original"},domains=("private",))
            denied=ts.get(secret)[1].ref
            # A current scope expansion blocks even the once eligible old record.
            ts.revise(source,1,{"note":"new restricted source"},refs=[denied])
            job=await self.job(j,g,tid)
            original=j.detail
            with patch.object(j,"detail",wraps=original) as detail:
                for target in (secret,source):
                    out=await self.lookup(job,thread=target)
                    self.assertEqual(out["revisions"],[])
                touched={c.args[0] for c in detail.call_args_list}
                self.assertFalse(touched.intersection({old,denied}))
                self.assertFalse((await self.lookup(job,query="hidden original"))["partial"])
                from pisces_h01.continuity.intention_history import intentions
                with self.assertRaisesRegex(Rejected,"history_scope"):
                    intentions(j,g.grant,g.grant.backends[job.u["provider"]],g.compiler.pair_digest,
                               dict(job.u,role="responder"),dict(kind="intention"))
            visible=ts.open("Public fixture",delta={"goal":"visible plan"})
            visible_row=ts.get(visible)[1]
            job=await self.job(j,g,tid)
            seq=j.events[visible_row.ref]["seq"]
            coord=j.intent_index.by_seq[seq]
            j.intent_index.by_seq[seq]=replace(coord,event=denied,thread=visible)
            with patch.object(j,"detail",wraps=original) as detail:
                with self.assertRaisesRegex(Rejected,"intent_index"):
                    await self.lookup(job,thread=visible)
                self.assertNotIn(denied,[c.args[0] for c in detail.call_args_list])
            j.intent_index.by_seq[seq]=coord
            self.assertEqual((await self.lookup(job,thread=visible))["revisions"][0]["step"],visible_row.ref)
        self.drive(run,paired_dm=True)

    def test_hard_coordinate_and_attachment_bound_and_cursor(self):
        async def run(j,tid,g,p):
            g.compiler.pair_digest=hashed("paired-user")
            ts=Threads(j)
            target=ts.open("Unique ancient marker",delta={"goal":"one target"})
            ref=ts.get(target)[1].ref
            # 100 signed revision coordinates, then irrelevant non-intention rows.
            for i in range(100):
                ts.open(f"Intervening activity {i}",delta={"goal":f"Other plan {i}"})
            for i in range(4):
                ts.open(f"Page only {i}",delta={"position":"page 8"})
            job=await self.job(j,g,tid)
            # Deny any iteration of full journal order; len remains available.
            class NoScan(list):
                def __iter__(self): raise AssertionError("full journal scan")
                def __reversed__(self): raise AssertionError("full journal scan")
            original=j.detail
            # Test lookup function inside native Job call while stubbing only
            # freshness check to avoid unrelated Gateway order traversal.
            saved=j.order
            j.order=NoScan(saved)
            try:
                with patch.object(j,"detail",wraps=original) as detail,patch.object(job,"check"):
                    first=await self.lookup(job,query="unique ancient marker")
                    self.assertEqual(first["revisions"],[])
                    self.assertTrue(first["partial"])
                    self.assertEqual(first["match_status"],"unknown")
                    self.assertLessEqual(detail.call_count,96)
                    self.assertNotIn(ref,[x.args[0] for x in detail.call_args_list])
                    blank=await self.lookup(job,limit=1)
                    self.assertTrue(blank["partial"])
                    self.assertTrue(blank["revisions"])
                    nxt=await job.job_tool(dict(type="job",op="experience",data=first["next"]))
                    self.assertEqual([r["step"] for r in nxt["revisions"]],[ref])
            finally:
                j.order=saved
        self.drive(run,paired_dm=True,duration=300000)

    def test_derived_index_fault_does_not_stop_signed_journal_replay_repairs(self):
        async def run(j,tid,g,p):
            g.compiler.pair_digest=hashed("paired-user")
            ts=Threads(j)
            source=ts.open("Scope changes",delta={"goal":"historical plan"})
            ref=ts.get(source)[1].ref
            private=ts.open("Scoped",delta={"note":"private evidence"},domains=("private",))
            scope=j.intent_index.scope[source]
            j.intent_index.by_scope[scope].remove(j.events[ref]["seq"])
            # Index mutation failure is isolated from authoritative append/reduction.
            revision=ts.revise(source,1,{"note":"scope expanded"},refs=[ts.get(private)[1].ref])
            self.assertEqual(ts.get(source)[1].ref,revision)
            self.assertIsNone(j.intent_index)
            job=await self.job(j,g,tid)
            with self.assertRaisesRegex(Rejected,"history_index_unavailable"):
                await self.lookup(job)
            rebuilt=replay(self.control)
            self.assertEqual(rebuilt.checksum(),j.checksum())
            self.assertIsNotNone(rebuilt.intent_index)
            self.assertFalse(list(rebuilt.intent_index.slice(len(rebuilt.order)+1,{"synthetic"},source)))
        self.drive(run,paired_dm=True)

    def test_fragment_integrity_pair_cursor_and_excluded_followup(self):
        async def run(j,tid,g,p):
            g.compiler.pair_digest=hashed("paired-user")
            ts=Threads(j)
            source=ts.open("Long goal",delta={"goal":"日光 urgent plan "*250})
            ref=ts.get(source)[1].ref
            job=await self.job(j,g,tid)
            page=await self.lookup(job,thread=source,page_bytes=1024)
            digest=page["record_hash"]
            fragments=[]
            for _ in range(100):
                self.assertEqual(page["offset"],len("".join(fragments)))
                self.assertEqual(page["record_hash"],digest)
                fragments.append(page["fragment"])
                nxt=page["next"]
                if "offset" not in nxt:
                    break
                page=await job.job_tool(dict(type="job",op="experience",data=nxt))
            self.assertGreater(len(fragments),1)
            record=json.loads("".join(fragments))
            self.assertEqual(hashed(record),digest)
            self.assertEqual(record["step"],ref)
            self.assertEqual(record["fields"]["goal"]["value"],"日光 urgent plan "*250)
            self.assertFalse(job.recalled_experiences)
            # Signed follow-up marker precedes creation in the real protocol.
            # Minimal fixture tests exclusion independently of message delivery.
            blocked=uuid4()
            j.emit("followup.opened",[change("followup",blocked,None,dict(thread=blocked,
                state="queued",grant=j.grant,epoch=j.epoch,reply=uuid4(),version=1,
                trigger=uuid4(),at=j.clock()))],facts=dict(state="queued"))
            ts.open("Paired task",tid=blocked,delta={"goal":"paired-only objective"})
            denied=ts.get(blocked)[1].ref
            with patch.object(j,"detail",wraps=j.detail) as detail:
                result=await self.lookup(job,thread=blocked)
                self.assertEqual(result["revisions"],[])
                self.assertFalse(result["partial"])
                self.assertNotIn(denied,[x.args[0] for x in detail.call_args_list])
        self.drive(run,paired_dm=True)
