"""Old current signed factual recall beyond the 192-workset recent window."""
import asyncio
from unittest.mock import patch
from continuity_fixture import AsyncCase, Provider, invoke
from pisces_h01.codec import canonical
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads, image_impression_sources
from test_workspace import continuity


class OldFactCue(AsyncCase):
    def test_exact_cue_promotes_old_current_fact_and_claim_beyond_192(self):
        self.exercise(193,False)

    def test_full_window_wire_uses_actual_193_signed_distractors(self):
        self.exercise(193,True)

    def test_compact_wire_uses_same_common_election_and_live_revocation(self):
        from pisces_h01.continuity import cognition_memory as memory
        # The true 192 cutoff is independently tested above. A compact
        # four-record cutoff exercises identical Gateway, board and revocation
        # plumbing without a second 386-write fixture after transport loss.
        with patch.object(memory,"MAX_RECORDS",2):
            self.exercise(5,True)

    def exercise(self,distractor_count,do_wire):
        async def run():
            flash=Backend("deepseek","deepseek-flash","text",6,("synthetic",),max_output=1024)
            async with self.env(calls=12,receive=1024,duration=600000,extra=(Provider(flash),),
                scheduling=Scheduling(image_cognition=True,image_recall=True),
                options=dict(workspace=True,common_attention=True)) as (j,reader,g,p):
                ts=Threads(j)
                cue="xylophane estuary"
                source=ts.open("Old factual record",delta={"note":cue+" signed sediment reading."})
                source_ref=ts.get(source)[1].ref
                ts.transition(source,1,"dormant","saved")
                claim=ts.open("Old interpretation")
                claim_ref=ts.revise(claim,1,dict(impression=dict(cue=cue,statement="Sediment is probably seasonal.",
                        assessment="tentative",supports=[source_ref],challenges=[])),impression_refs=[source_ref])
                ts.transition(claim,2,"dormant","saved")
                private=ts.open("Private test",delta={"note":cue+" PRIVATE SENTINEL"},domains=("private",))
                private_ref=ts.get(private)[1].ref
                ts.transition(private,1,"dormant","saved")
                # Every distractor is an actual signed, current, eligible fact.
                # The newest 192 contain none of the two target worksets.
                distractors=[]
                for i in range(distractor_count):
                    distractors.append(ts.open("Distractor",delta={"note":f"Workshop inventory reading {i}."}))
                ts.revise(reader,1,dict(topic=cue))
                from pisces_h01.continuity import cognition_memory as memory
                self.assertGreater(sum(j.events[w.ref]["seq"]>j.events[claim_ref]["seq"] for w in j.items("workset").values()),memory.MAX_RECORDS*memory.MAX_PAGES)
                encoded=[]
                def encoder(texts):
                    encoded.extend(texts)
                    return [(0.,0.) for _ in texts]
                g.image_cognition.memory_encoder=encoder
                def refs(hits):
                    return {x["ref"] for h in hits for x in (h["seed"],*h["linked"])}
                hits=g.image_cognition._memory({"synthetic"},cue,include_intentions=True)
                self.assertTrue({source_ref,claim_ref}<=refs(hits),hits)
                index=j.intent_index.facts
                self.assertLessEqual(len(index.lookup("Workshop inventory reading",{"synthetic"})),96)
                self.assertEqual(len(index.lookup("Workshop inventory reading",{"synthetic"})),min(96,distractor_count))
                self.assertTrue(all(len(k)==32 for bucket in index.postings.values() for k in bucket))
                # No raw order traversal even on the oldest query.
                class NoScan(list):
                    def __iter__(self): raise AssertionError("raw history scan")
                    def __reversed__(self): raise AssertionError("raw history scan")
                order=j.order; j.order=NoScan(order)
                try:
                    self.assertTrue({source_ref,claim_ref}<=refs(g.image_cognition._memory({"synthetic"},cue,include_intentions=True)))
                finally:
                    j.order=order
                self.assertFalse(any("private sentinel" in x for x in encoded))
                self.assertNotIn(private_ref,refs(hits))
                if not do_wire:
                    print(f"DIRECT: {distractor_count} signed distractors, old fact + claim matched, index memberships={index.memberships}",flush=True)
                    rebuilt=replay(self.control)
                    self.assertEqual(rebuilt.checksum(),j.checksum())
                    self.assertEqual(rebuilt.intent_index.facts.rows,index.rows)
                    return
                # Dormancy only needed for the actual common-board path, so
                # the matched red source check does not do unnecessary writes.
                for tid in distractors:
                    ts.transition(tid,1,"dormant","saved")
                board=g.compiler.workspace
                with patch.object(board,"_collect",return_value=([],"normal",8,12000,[],0)):
                    out=await g.submit(invoke(reader,preferred_backend="codex"))
                    self.assertTrue(out.usable)
                    pkt,wire=p.calls[-1]
                    card=[x for x in continuity(wire)["image_workspace"] if x["kind"]=="recall"]
                    shown={x["ref"] for c in card for x in (c["body"]["seed"],*c["body"]["linked"])}
                    self.assertTrue({source_ref,claim_ref}<=shown,card)
                    part=next(x for x in pkt.manifest["included"] if x["kind"]=="image_workspace")
                    self.assertEqual(part["common_board"],j.get("cursor","board").ref)
                    claim_cards=[c for c in card if c["body"]["seed"]["ref"]==claim_ref]
                    self.assertEqual(len(claim_cards),1)
                    self.assertEqual(claim_cards[0]["body"]["seed"]["status"],"tentative")
                    self.assertIn(source_ref,image_impression_sources(j,j.get("unit",out.id).data))
                    self.assertNotIn(claim_ref,image_impression_sources(j,j.get("unit",out.id).data))
                    self.assertNotIn(private_ref,canonical(part))
                    ts.revise(source,ts.get(source)[0].version,{"note":"A corrected, unrelated finding."})
                    self.assertFalse(g.valid(pkt.envelope))
                    changed=g.image_cognition._memory({"synthetic"},cue,include_intentions=True)
                    self.assertFalse({source_ref,claim_ref}&refs(changed))
                    out2=await g.submit(invoke(reader,preferred_backend="codex"))
                    self.assertTrue(out2.usable)
                    self.assertNotIn(source_ref,canonical(p.calls[-1][0].manifest))
                rebuilt=replay(self.control)
                self.assertEqual(rebuilt.checksum(),j.checksum())
                self.assertEqual(rebuilt.intent_index.facts.rows,j.intent_index.facts.rows)
                self.assertEqual(rebuilt.intent_index.facts.memberships,j.intent_index.facts.memberships)
        asyncio.run(asyncio.wait_for(run(),300))

    def test_live_scope_narrowing_and_derived_index_fault_degrade_without_authority(self):
        async def run(j,t,g,p):
            from pisces_h01.continuity.threads import image_recall_current, impression_stale
            ts=Threads(j)
            src=ts.open("Local",delta={"note":"old unique evidence"})
            ref=ts.get(src)[1].ref
            claim=ts.open("Claim")
            ts.revise(claim,1,dict(impression=dict(cue="unique evidence",statement="Maybe one sample",assessment="tentative",supports=[ref],challenges=[])),impression_refs=[ref])
            private=ts.open("Private",delta={"note":"restricted trigger"},domains=("private",))
            index=j.intent_index.facts
            self.assertTrue(any(c.ref==ref for c in index.lookup("unique evidence",{"synthetic"})))
            # Existing signed thread-link changes thread scope without changing the workset ref.
            ts.link(src,ts.get(src)[0].version,private)
            self.assertEqual(ts.get(src)[1].ref,ref)
            self.assertFalse(image_recall_current(j,ref,src,{"synthetic"}))
            self.assertTrue(impression_stale(j,ts.get(claim)[1].data["material"]["impression"]))
            self.assertFalse(any(c.ref==ref for c in index.lookup("unique evidence",{"synthetic"})))
            # Corrupt only this accelerator's posting; subsequent signed write still succeeds.
            fact=index.rows[(src,"workset")]
            key=next(iter(fact.anchors))
            index.postings[fact.domains][key].remove(fact.coordinate())
            revised=ts.revise(src,ts.get(src)[0].version,dict(note="revised after accelerator fault"))
            self.assertEqual(ts.get(src)[1].ref,revised)
            self.assertIsNotNone(j.intent_index)
            self.assertIsNone(j.intent_index.facts)
            rebuilt=replay(self.control)
            self.assertEqual(rebuilt.checksum(),j.checksum())
            self.assertIsNotNone(rebuilt.intent_index.facts)
        self.drive(run)
