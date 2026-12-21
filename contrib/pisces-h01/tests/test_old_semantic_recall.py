"""Real common Gateway beyond the 192-candidate window, deterministic local adapter.

The local fixture maps a held-out cross-language cue to related evidence. It
tests routing, not real embedding-model language accuracy.
"""
import asyncio
from unittest.mock import patch
from continuity_fixture import AsyncCase,Provider,invoke
from pisces_h01.codec import canonical
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads,image_impression_sources
from test_workspace import continuity


class OldSemanticRecall(AsyncCase):
    def test_semantic_selection_old_claim_and_link_over_actual_gateway(self):
        self.exercise(193)

    def test_compact_semantic_wire_no_matching_card_after_revision(self):
        from pisces_h01.continuity import cognition_memory as memory
        with patch.object(memory,"MAX_RECORDS",2):
            self.exercise(5)

    def exercise(self,distractors):
        async def run():
            batches=[]
            def encoder(texts):
                batches.append(tuple(texts))
                return [(1.,0.,0.) if "靠船" in x or "ferry berth" in x else (0.,1.,0.) for x in texts]
            flash=Backend("deepseek","deepseek-flash","text",6,("synthetic",),max_output=1024)
            async with self.env(calls=12,receive=1024,duration=600000,extra=(Provider(flash),),
                    scheduling=Scheduling(admitted=1,queue=3,image_cognition=True,image_recall=True),
                    options=dict(workspace=True,common_attention=True,memory_encoder=encoder)) as (j,reader,g,p):
                ts=Threads(j)
                source=ts.open("Prior maintenance report",delta={"note":"Observed an obstruction, site west."})
                source_ref=ts.get(source)[1].ref
                ts.transition(source,1,"dormant","saved")
                claim=ts.open("Earlier interpretation")
                claim_ref=ts.revise(claim,1,dict(impression=dict(cue="ferry berth",statement="The coast access is likely closed.",
                        assessment="tentative",supports=[source_ref],challenges=[])),impression_refs=[source_ref])
                ts.transition(claim,2,"dormant","saved")
                private=ts.open("Private",delta={"note":"Private sentinel ferry berth"},domains=("private",))
                private_ref=ts.get(private)[1].ref
                # Genuine signed current worksets, not a modified MAX_RECORDS
                # window or fabricated projection.
                for i in range(distractors):
                    ts.open("Workshop inventory",delta={"note":f"Unrelated museum inventory {i}."})
                cue="何处不能靠船"
                ts.revise(reader,1,dict(topic=cue))
                from pisces_h01.continuity import cognition_memory as memory
                self.assertGreater(sum(j.events[w.ref]["seq"]>j.events[claim_ref]["seq"] for w in j.items("workset").values()),memory.MAX_RECORDS*memory.MAX_PAGES)
                # Actual lexical-only control on identical source data.
                g.image_cognition.memory_encoder=None
                self.assertEqual(g.image_cognition._memory({"synthetic"},cue,include_intentions=True),[])
                g.image_cognition.memory_encoder=encoder
                board=g.compiler.workspace;wire_seen=[]
                async def offline(pkt,activity,wire):
                    cards=[c for c in continuity(wire).get("image_workspace",[]) if c["kind"]=="recall"]
                    wire_seen.append(cards)
                    if len(wire_seen)==1:
                        old=[c for c in cards if c["body"]["seed"]["ref"]==claim_ref]
                        self.assertEqual(len(old),1,cards)
                        self.assertEqual(old[0]["body"]["seed"]["status"],"tentative")
                        self.assertIn(source_ref,[x["ref"] for x in old[0]["body"]["linked"]])
                        # Cause a revision while the presented context is in flight.
                        ts.revise(source,ts.get(source)[0].version,{"note":"Corrected report: no obstruction."})
                    return "offline fixture answer"
                p.respond=offline
                with patch.object(board,"_collect",return_value=([],"normal",8,12000,[],0)):
                    first=await g.submit(invoke(reader,preferred_backend="codex"))
                    self.assertFalse(first.usable)
                    firstpkt=p.calls[0][0]
                    self.assertFalse(g.valid(firstpkt.envelope))
                    self.assertNotIn(private_ref,canonical(firstpkt.manifest))
                    # Actual signed evidence still distinguishes fact source
                    # from tentative claim; model output not judged here.
                    cited=image_impression_sources(j,j.get("unit",first.id).data)
                    self.assertNotIn(claim_ref,cited)
                    second=await g.submit(invoke(reader,preferred_backend="codex"))
                    self.assertTrue(second.usable,(second.receipt.reason,g.controls.reason,len(p.calls),wire_seen))
                    self.assertFalse({source_ref,claim_ref}&{x["ref"] for c in wire_seen[-1] for x in (c["body"]["seed"],*c["body"]["linked"])})
                self.assertTrue(any("靠船" in x for b in batches for x in b))
                self.assertTrue(any("ferry berth" in x for b in batches for x in b))
                self.assertFalse(any("private sentinel" in x for b in batches for x in b))
                self.assertTrue(all(len(b)<=97 for b in batches))
                self.assertFalse(any(f.ref==source_ref for f,_,_ in j.intent_index.facts.dense.rows.values()))
                fresh=replay(self.control)
                self.assertEqual(fresh.checksum(),j.checksum())
                self.assertIsNone(fresh.intent_index.facts.dense)
                self.assertEqual(fresh.intent_index.facts.coordinates,j.intent_index.facts.coordinates)
                print(f"semantic real wire: {distractors} newer facts; lexical control miss, paraphrase hit, old signed link, revision invalidated; local fixture only",flush=True)
        asyncio.run(asyncio.wait_for(run(),300))

    def test_bounded_progress_and_no_raw_history_scan(self):
        async def run(j,reader,g,p):
            from pisces_h01.continuity import cognition_memory as memory
            from pisces_h01.continuity.semantic_fact_cache import PAGE,CANDIDATES,MAX_FLOATS
            ts=Threads(j);batches=[]
            # The requested older fact starts beyond the first incremental
            # semantic page and far outside a compact recent control.
            for i in range(PAGE+3):
                ts.open("Prior note",delta={"note":f"Neutral ledger {i}"})
            source=ts.open("Translated idea",delta={"note":"Ferry berth unavailable west"})
            ref=ts.get(source)[1].ref
            for i in range(5):
                ts.open("Recent note",delta={"note":f"Unrelated inventory {i}"})
            private=ts.open("Private",delta={"note":"Private sentinel ferry berth"},domains=("private",))
            private_ref=ts.get(private)[1].ref
            def encoder(texts):
                batches.append(tuple(texts))
                return [(1.,0.) if "靠船" in x or "ferry berth" in x else (0.,1.) for x in texts]
            g.image_cognition.memory_encoder=encoder
            class NoScan(list):
                def __iter__(self):raise AssertionError("raw order")
                def __reversed__(self):raise AssertionError("raw order")
            saved=j.order;j.order=NoScan(saved)
            try:
                with patch.object(memory,"MAX_RECORDS",2):
                    first=g.image_cognition._memory({"synthetic"},"何处不能靠船")
                    self.assertNotIn(ref,{x["seed"]["ref"] for x in first})
                    second=g.image_cognition._memory({"synthetic"},"何处不能靠船")
                    self.assertIn(ref,{x["seed"]["ref"] for x in second})
                    self.assertNotIn(private_ref,canonical(second))
            finally:j.order=saved
            cache=j.intent_index.facts.dense
            self.assertLessEqual(cache.floats,MAX_FLOATS)
            self.assertTrue(all(len(x)<=PAGE+1 for x in batches))
            self.assertFalse(any("private sentinel" in x for b in batches for x in b))
            self.assertTrue(any(f.ref==ref for f,_,_ in cache.rows.values()))
            ts.link(source,ts.get(source)[0].version,private)
            self.assertFalse(any(f.ref==ref for f,_,_ in cache.rows.values()))
            with patch.object(memory,"MAX_RECORDS",2):
                self.assertNotIn(ref,canonical(g.image_cognition._memory({"synthetic"},"何处不能靠船")))
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,scheduling=Scheduling(image_cognition=True,image_recall=True,broadcast=False),
                   options=dict(workspace=True))
