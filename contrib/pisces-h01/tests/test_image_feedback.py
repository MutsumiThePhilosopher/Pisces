"""Matched histories through Gateway, Job proposal and signed commit; no shell worker."""
import json

from continuity_fixture import AsyncCase, invoke
from pisces_h01.codec import Rejected
from pisces_h01.continuity.actions import Broker, Job
from pisces_h01.continuity.journal import replay, uuid4
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


class Feedback(AsyncCase):
    def test_cited_experience_affects_subsequent_request_and_revision_survives_replay(self):
        async def run(j,t,g,p):
            threads=Threads(j)
            cue="estuary salinity"
            old=threads.open(cue,delta={"note":cue+" preliminary: runoff may dominate."})
            new=threads.open(cue,delta={"note":cue+" correction: tide dominates."})
            missing=threads.open("Laundry",delta={"note":"Detergent receipt."})
            ar,br,unseen=[threads.get(i)[1].ref for i in (old,new,missing)]
            work=threads.open(cue)
            broker=Broker(g,self.native)
            first=await g.submit(invoke(work))
            u=j.get("unit",first.id).data
            self.assertTrue(first.usable)
            self.assertIsNotNone(u["presented"])
            options=json.loads(p.calls[-1][1]["messages"][-1]["content"].split("\n",1)[1])
            self.assertEqual(set(options["image_recall_citations"]["refs"]),{ar,br})
            workset=threads.get(work)[1]
            action=uuid4()
            job=Job(broker,action,u,uuid4(),None)
            result=await job.job_tool(dict(type="job",op="keep",data=dict(impression=dict(
                cue=cue,statement="Provisional runoff hypothesis.",assessment="tentative",
                supports=[ar],challenges=[]))))
            self.assertFalse(result["committed"])
            self.assertEqual(threads.get(work)[1],workset)
            with self.assertRaisesRegex(Rejected,"duplicate_delta"):
                await job.job_tool(dict(type="job",op="keep",data=job.delta))
            receipt=await broker.record(action,"finished",request=first.id,thread=work,rc=0)
            wrong=await broker.record(uuid4(),"finished",request=uuid4(),thread=work,rc=0)
            with self.assertRaisesRegex(Rejected,"image_impression_receipt"):
                threads.revise(work,1,job.delta,unit=first.id,receipts=[wrong])
            with self.assertRaisesRegex(Rejected,"impression_unseen"):
                bad=dict(job.delta["impression"],supports=[unseen])
                threads.revise(work,1,dict(impression=bad),unit=first.id,receipts=[receipt])
            r1=threads.revise(work,1,job.delta,unit=first.id,receipts=[receipt])
            self.assertEqual(j.detail(r1)["facts"]["workspace_citations"],[ar])
            with self.assertRaisesRegex(Rejected,"stale_revision"):
                threads.revise(work,1,job.delta,unit=first.id,receipts=[receipt])
            second=await g.submit(invoke(work))
            claim=dict(job.delta["impression"],statement="Tide dominates after the corrected reading.",
                       assessment="revised",challenges=[br])
            other_receipt=await broker.record(uuid4(),"finished",request=second.id,thread=work,rc=0)
            r2=threads.revise(work,2,dict(impression=claim),unit=second.id,receipts=[other_receipt])
            self.assertEqual(j.detail(r2)["facts"]["workspace_citations"],[br])
            next_thread=threads.open(cue)
            third=await g.submit(invoke(next_thread))
            self.assertTrue(third.usable)
            future=json.loads(p.calls[-1][1]["messages"][-1]["content"].split("\n",1)[1])
            recall=[c["body"] for c in future["image_workspace"] if c["kind"]=="recall"]
            self.assertTrue(any(c["seed"]["ref"]==r2 and claim["statement"] in c["seed"]["excerpt"]
                                for c in recall),recall)
            self.assertEqual(Threads(replay(self.control)).get(work)[1].data["material"]["impression"],claim)
            self.assertIn(r1,j.events[r2]["refs"])
        self.drive(run,scheduling=Scheduling(image_cognition=True),options=dict(workspace=True))

    def test_replaced_source_cannot_be_committed_after_presentation(self):
        async def run(j,t,g,p):
            threads=Threads(j)
            source=threads.open("estuary",delta=dict(note="estuary tide reading"))
            ref=threads.get(source)[1].ref
            work=threads.open("estuary")
            out=await g.submit(invoke(work))
            old=j.get("unit",out.id).data
            self.assertTrue(any(ref in i.get("recalls",{}) for i in old["manifest"]["included"]))
            threads.revise(source,1,dict(note="estuary reading corrected"))
            broker=Broker(g,self.native)
            act=await broker.record(uuid4(),"finished",request=out.id,thread=work,rc=0)
            claim=dict(cue="estuary",statement="The tide reading was inferred.",assessment="tentative",
                       supports=[ref],challenges=[])
            with self.assertRaisesRegex(Rejected,"impression_unseen"):
                threads.revise(work,1,dict(impression=claim),unit=out.id,receipts=[act])
        self.drive(run,scheduling=Scheduling(image_cognition=True),options=dict(workspace=True))

    def test_derived_current_impression_is_suspended_until_replacement_is_acknowledged(self):
        async def run(j,t,g,p):
            threads=Threads(j)
            cue="estuary salinity"
            source=threads.open(cue,delta=dict(note=cue+" preliminary: runoff dominant"))
            ar=threads.get(source)[1].ref
            draft=dict(cue=cue,statement=cue+" inferred runoff",assessment="tentative",
                       supports=[ar],challenges=[])
            old=threads.revise(t,1,dict(impression=draft),impression_refs=[ar])
            def impression_refs():
                return {v["seed"]["ref"] for v in g.image_cognition._memory({"synthetic"},cue)
                        if v["seed"]["kind"]=="impression"}
            self.assertIn(old,impression_refs())
            replacement=threads.revise(source,1,dict(note=cue+" correction: tide dominant"))
            self.assertNotIn(old,impression_refs())
            fixed=dict(draft,statement=cue+" inferred tide",assessment="revised",challenges=[replacement])
            latest=threads.revise(t,2,dict(impression=fixed),impression_refs=[replacement])
            self.assertIn(latest,impression_refs())
            self.assertIn(old,j.events[latest]["refs"])
        self.drive(run,scheduling=Scheduling(image_cognition=True),options=dict(workspace=True))

    def test_midflight_source_replacement_marks_reply_unusable(self):
        async def run(j,t,g,p):
            threads=Threads(j)
            source=threads.open("estuary",delta=dict(note="estuary tide reading"))
            ref=threads.get(source)[1].ref
            work=threads.open("estuary")
            async def revise_between_wire_and_return(packet,activity,request):
                self.assertTrue(any(ref in i.get("recalls",{}) for i in packet.manifest["included"]))
                threads.revise(source,1,dict(note="estuary reading corrected"))
                return "The first reading still controls."
            p.respond=revise_between_wire_and_return
            result=await g.submit(invoke(work))
            self.assertEqual(result.state,"completed")
            self.assertFalse(result.usable)
            self.assertIsNotNone(j.get("unit",result.id).data["presented"])
            self.assertFalse(j.items("action"))
        self.drive(run,scheduling=Scheduling(image_cognition=True),options=dict(workspace=True))
