"""Offline multi-episode source, revision and replay checks."""
from continuity_fixture import AsyncCase
from pisces_h01.codec import Rejected, hashed
from pisces_h01.continuity.journal import replay, uuid4
from pisces_h01.continuity.recall import experiences
from pisces_h01.continuity.threads import Threads
import test_managed_direct as direct


class Impression(AsyncCase):
    setUp=direct.Direct.setUp

    def test_counterevidence_cross_episode_revises_but_does_not_overwrite(self):
        async def scenario(j,work,g,p):
            threads=Threads(j)
            bind=hashed("paired-user")
            grant=g.grant
            backend=grant.backends[grant.primary]
            def recall(query,**extra):
                return experiences(j,grant,backend,bind,dict(query=query,**extra))

            support=threads.open("引水工程管理局",delta={"note":"老职工介绍桃园业务楼开放。"})
            s=threads.get(support)[1].ref
            for n in range(8):
                threads.open("无关",delta={"note":f"今天看过第 {n} 段材料。"})
            self.assertEqual(recall("桃园 水电")[1],[])
            self.assertEqual(recall("桃园")[1],[s])
            self.assertEqual(recall("引水工程项目",match="association")[1],[s])
            initial=dict(cue="桃园工作印象",statement="我以为业务楼对外开放。",assessment="tentative",
                         supports=[s],challenges=[])
            with self.assertRaisesRegex(Rejected,"impression_unseen"):
                threads.revise(work,1,{"impression":initial},impression_refs=[uuid4()])
            r1=threads.revise(work,1,{"impression":initial},impression_refs=recall("桃园")[1])

            contradict=threads.open("访客现行告示",delta={"note":"现行水电检修公告：业务楼不对外开放。"})
            c=threads.get(contradict)[1].ref
            self.assertEqual(recall("水电检修")[1],[c])
            updated=dict(initial,statement="检修期间暂停对外开放。",assessment="revised",challenges=[c])
            with self.assertRaisesRegex(Rejected,"impression_unseen"):
                threads.revise(work,2,{"impression":updated})
            with self.assertRaisesRegex(Rejected,"impression_lineage"):
                threads.revise(work,2,{"impression":dict(updated,cue="other")},impression_refs=[c])
            r2=threads.revise(work,2,{"impression":updated},impression_refs=[c])
            self.assertIn(s,j.events[r1]["refs"])
            self.assertIn(c,j.events[r2]["refs"])
            self.assertIn(r1,j.events[r2]["refs"])
            records,refs=recall("桃园工作印象")
            self.assertEqual(refs,[r2,r1])
            self.assertEqual([r["material"]["impression"] for r in records["revisions"]],[updated,initial])
            self.assertEqual(threads.get(support)[1].ref,s)
            self.assertEqual(threads.get(contradict)[1].ref,c)
            recovered=Threads(replay(self.control))
            self.assertEqual(recovered.get(work)[1].data["material"]["impression"],updated)
            self.assertEqual(p.calls,[])
        self.drive(scenario,paired_dm=True)



    def test_action_interface_records_only_returned_sources(self):
        from types import SimpleNamespace as NS
        from pisces_h01.continuity.actions import Job

        async def scenario(j,work,g,p):
            threads=Threads(j)
            tid=threads.open("Local manual",delta={"note":"Ventilation checklist excerpt."})
            source=threads.get(tid)[1].ref
            g.compiler.pair_digest=hashed("paired-user")
            broker=NS(j=j,c=self.control,g=g,check=lambda unit: None)
            job=Job(broker,uuid4(),{"provider":g.grant.primary},uuid4(),None)
            for query,expected in [("not present",set()),("ventilation",{source})]:
                await job.job_tool(dict(type="job",op="experience",data={"query":query}))
                self.assertEqual(job.recalled_experiences,expected)
            claim=dict(cue="Ventilation",statement="The handbook puts ventilation first.",
                       assessment="tentative",supports=[source],challenges=[])
            await job.job_tool(dict(type="job",op="keep",data={"impression":claim}))
            threads.revise(work,1,job.delta,impression_refs=job.recalled_experiences)
            self.assertEqual(threads.get(work)[1].data["material"]["impression"],claim)
            self.assertEqual(p.calls,[])
        self.drive(scenario,paired_dm=True)
