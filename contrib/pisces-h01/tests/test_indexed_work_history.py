"""Real native Job authority, bounded signed workset history and local semantic pages."""
from dataclasses import replace
from unittest.mock import patch
from continuity_fixture import AsyncCase,invoke
from pisces_h01.codec import Rejected,hashed
from pisces_h01.continuity.actions import Broker,Job
from pisces_h01.continuity.journal import replay,uuid4,View
from pisces_h01.continuity.recall import SCAN_LIMIT
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
import test_managed_direct as fixture


class IndexedWorkHistory(AsyncCase):
    setUp=fixture.Direct.setUp

    def test_semantic_pages_exact_current_and_historical_scope(self):
        async def run(j,tid,g,p):
            g.compiler.pair_digest=hashed("paired-user")
            ts=Threads(j)
            src=ts.open("Earlier coast",delta={"note":"Ferry berth closed west."})
            old=ts.get(src)[1].ref
            new=ts.revise(src,1,{"note":"Ferry berth reopened east."})
            other=ts.open("Earlier restricted evidence",delta={"note":"Private marker ferry berth"})
            restricted_prior=ts.get(other)[1].ref
            private=ts.open("Private",delta={"note":"Private sentinel ferry berth"},domains=("private",))
            denied=ts.get(private)[1].ref
            ts.link(other,ts.get(other)[0].version,private)
            for i in range(SCAN_LIMIT+2):
                ts.open("Workshop",delta={"note":f"Unrelated record {i}."})
            # Real Gateway-backed native job, no fake source cursor.
            out=await g.submit(invoke(tid))
            self.assertTrue(out.usable)
            job=Job(Broker(g,self.native),uuid4(),j.get("unit",out.id).data,uuid4(),None)
            calls=[]
            def encoder(texts):
                calls.append(tuple(texts))
                return [(1.,0.) if "靠船" in x or "ferry berth" in x else (0.,1.) for x in texts]
            g.image_cognition.memory_encoder=encoder
            query={"query":"何处可以靠船","match":"semantic","limit":1}
            touched=[]
            detail=j.detail
            def track(ref):
                touched.append(ref);return detail(ref)
            class NoScan(list):
                def __iter__(self):raise AssertionError("raw history traversal")
                def __reversed__(self):raise AssertionError("raw history traversal")
            saved=j.order;j.order=NoScan(saved)
            try:
                with patch.object(j,"detail",side_effect=track):
                    first=await job.job_tool(dict(type="job",op="experience",data=query))
                    self.assertEqual(first["revisions"],[])
                    self.assertIn("next",first)
                    self.assertLessEqual(len(touched),SCAN_LIMIT)
                    second=await job.job_tool(dict(type="job",op="experience",data=first["next"]))
                    self.assertEqual([x["step"] for x in second["revisions"]],[new])
                    self.assertEqual(second["revisions"][0]["revision_status"],"current")
                    self.assertTrue(second["semantic_available"])
                    third=await job.job_tool(dict(type="job",op="experience",data=second["next"]))
                    self.assertEqual([x["step"] for x in third["revisions"]],[old])
                    self.assertEqual(third["revisions"][0]["revision_status"],"historical")
            finally:j.order=saved
            self.assertNotIn(denied,touched);self.assertNotIn(restricted_prior,touched)
            self.assertFalse(any("private sentinel" in x or "private marker" in x for b in calls for x in b))
            self.assertTrue(all(len(b)<=SCAN_LIMIT+1 for b in calls))
            self.assertEqual(job.recalled_experiences,{old,new})
            seq=j.events[new]["seq"];index=j.intent_index.history;coord=index.rows[seq]
            index.rows[seq]=replace(coord,ref=denied)
            with patch.object(j,"detail",side_effect=AssertionError("forged coordinate read")):
                with self.assertRaisesRegex(Rejected,"history_index"):
                    await job.job_tool(dict(type="job",op="experience",data={"before":seq+1,"query":"ferry"}))
            index.rows[seq]=coord
            with patch.object(View,"detail",side_effect=AssertionError("replay extra historical detail")):
                rebuilt=replay(self.control)
            self.assertEqual(rebuilt.checksum(),j.checksum())
            self.assertEqual(rebuilt.intent_index.history.rows,index.rows)
            print("native experience: 96-coordinate page; historical and current sources, local semantic, scope revocation and poisoned coordinate fail closed",flush=True)
        self.drive(run,paired_dm=True,scheduling=Scheduling(image_cognition=True,image_recall=True,broadcast=False),
                   options=dict(workspace=True),duration=600000)
