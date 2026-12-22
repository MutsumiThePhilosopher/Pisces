"""Actual Gateway recall under recent non-candidate workset pressure."""
from continuity_fixture import AsyncCase, invoke
from pisces_h01.codec import canonical
from pisces_h01.continuity.cognition_memory import MAX_RECORDS
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from test_workspace import continuity


class RecallCandidateWindow(AsyncCase):
    def test_recent_empty_and_unauthorized_rows_do_not_hide_old_current_source(self):
        async def run(j,t,g,p):
            threads=Threads(j)
            source=threads.open("Older note",delta={"note":"cobalt inlet calibration west"})
            old=threads.get(source)[1].ref
            secret=threads.open("Restricted",delta={"note":"cobalt inlet private diversion"},
                                domains=("private",))
            denied=threads.get(secret)[1].ref
            for i in range(MAX_RECORDS):
                threads.open(f"Empty recent notebook {i}")
            question=threads.open("cobalt inlet")
            seen=[]
            refs=[]
            async def offline(pkt,activity,wire):
                cards=[c for c in continuity(wire).get("image_workspace",[]) if c["kind"]=="recall"]
                hits=[c["body"]["seed"] for c in cards]
                seen.append(hits)
                refs.append([x for row in pkt.manifest["included"] if row["kind"]=="image_workspace"
                             for x in row["refs"]])
                if len(seen)==1 and any(x["ref"]==old for x in hits):
                    threads.revise(source,threads.get(source)[0].version,
                                   {"note":"cobalt inlet calibration east"})
                return canonical(hits)
            p.respond=offline
            first=await g.submit(invoke(question))
            self.assertEqual([x["ref"] for x in seen[0]],[old])
            self.assertIn("west",seen[0][0]["excerpt"])
            self.assertIn(old,refs[0])
            self.assertNotIn(denied,refs[0])
            self.assertFalse(first.usable)
            new=threads.get(source)[1].ref
            second=await g.submit(invoke(question))
            self.assertTrue(second.usable,second.receipt.reason)
            self.assertEqual([x["ref"] for x in seen[1]],[new])
            self.assertIn("east",seen[1][0]["excerpt"])
            self.assertNotIn(old,refs[1])
            self.assertNotIn(denied,refs[1])
            self.assertFalse(g.ledger.pending() or j.items("action") or j.items("reply"))
            self.assertEqual(len(p.calls),2)
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,scheduling=Scheduling(image_cognition=True,broadcast=False),
                   options=dict(workspace=True))


    def test_second_nonempty_page_dense_recall_is_native_and_scope_checked(self):
        async def run(j,t,g,p):
            threads=Threads(j)
            old=threads.open("Prior crossing",delta={"note":"The ferry berth is closed. West."})
            target=threads.get(old)[1].ref
            private=threads.open("Restricted",delta={"note":"Private sentinel the ferry berth is closed."},
                                 domains=("private",))
            denied=threads.get(private)[1].ref
            for i in range(MAX_RECORDS):
                threads.open(f"Recent record {i}",delta={"note":f"Unrelated museum inventory {i}"})
            question=threads.open("何处不能靠船")
            batches=[]
            def encoder(texts):
                batches.append(tuple(texts))
                return [(1.,0.) if ("靠船" in x or "ferry berth" in x) else (0.,1.)
                        for x in texts]
            g.image_cognition.memory_encoder=encoder
            seen=[]
            async def offline(pkt,activity,wire):
                cards=[c for c in continuity(wire).get("image_workspace",[]) if c["kind"]=="recall"]
                hits=[c["body"]["seed"] for c in cards]
                seen.append((hits,pkt.manifest))
                if len(seen)==1 and any(x["ref"]==target for x in hits):
                    threads.revise(old,threads.get(old)[0].version,
                                   {"note":"The ferry berth is closed. East."})
                return canonical(hits)
            p.respond=offline
            first=await g.submit(invoke(question))
            self.assertEqual([x["ref"] for x in seen[0][0]],[target])
            self.assertIn("west",seen[0][0][0]["excerpt"].lower())
            self.assertFalse(first.usable)
            changed=threads.get(old)[1].ref
            second=await g.submit(invoke(question))
            self.assertTrue(second.usable)
            self.assertEqual([x["ref"] for x in seen[1][0]],[changed])
            self.assertIn("east",seen[1][0][0]["excerpt"].lower())
            self.assertTrue(any(len(v)==MAX_RECORDS+1 for v in batches))
            self.assertTrue(any(len(v)<MAX_RECORDS+1 and any("ferry berth" in x for x in v)
                                for v in batches))
            self.assertTrue(all(len(v)<=MAX_RECORDS+1 for v in batches))
            self.assertFalse(any("private sentinel" in x for v in batches for x in v))
            self.assertNotIn(denied,canonical(seen))
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            self.assertFalse(g.ledger.pending() or j.items("action") or j.items("reply"))
        self.drive(run,scheduling=Scheduling(image_cognition=True,broadcast=False),
                   options=dict(workspace=True))
