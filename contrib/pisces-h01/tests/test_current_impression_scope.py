"""Signed same-text source revisions must not keep an out-of-scope current claim."""
from continuity_fixture import AsyncCase, invoke
from pisces_h01.codec import canonical
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads, impression_stale
from test_workspace import continuity


class CurrentImpressionScope(AsyncCase):
    def test_focus_suspends_superseded_claim_until_acknowledged(self):
        async def run(j, t, g, p):
            ts = Threads(j)
            source = ts.open("Station gauge", delta={"note": "Gauge reads west."})
            original = ts.get(source)[1].ref
            old = dict(cue="Gauge", statement="Use the west route.", assessment="tentative",
                       supports=[original], challenges=[])
            ts.revise(t, 1, {"impression": old}, impression_refs=[original])

            async def focus():
                self.assertTrue((await g.submit(invoke(t))).usable)
                return continuity(p.calls[-1][1])["focus"]

            initial = await focus()
            self.assertEqual(initial["workset"]["material"]["impression"], old)
            envelope = p.calls[-1][0].envelope
            ts.revise(source, 1, {"goal": "Repeat the gauge check."})
            self.assertTrue(g.valid(envelope))
            unchanged = await focus()
            self.assertEqual(unchanged["workset"]["material"]["impression"], old)
            self.assertTrue(g.valid(p.calls[-1][0].envelope))

            correction = ts.revise(source, 2, {"note": "Gauge reads east."})
            current = await focus()
            self.assertNotIn("impression", current["workset"]["material"])
            self.assertNotIn(old["statement"], canonical(current))
            self.assertEqual(current["impression_status"], dict(status="superseded", cue=old["cue"],
                                                                 supports=[original], challenges=[]))
            self.assertEqual(current["workset"]["material"]["open"], ["before", "after"])
            self.assertEqual(ts.get(t)[1].data["material"]["impression"], old)

            new = dict(old, statement="Use the east route.", assessment="revised", challenges=[correction])
            ts.revise(t, 2, {"impression": new}, impression_refs=[correction])
            resolved = await focus()
            self.assertEqual(resolved["workset"]["material"]["impression"], new)
            self.assertNotIn("impression_status", resolved)
            self.assertEqual(replay(self.control).checksum(), j.checksum())

        self.drive(run, calls=6, scheduling=Scheduling(broadcast=False), options=dict(workspace=True))

    def test_source_revision_after_focus_presentation_fences_effect(self):
        async def run(j, t, g, p):
            ts = Threads(j)
            source = ts.open("Station gauge", delta={"note": "Gauge reads west."})
            original = ts.get(source)[1].ref
            old = dict(cue="Gauge", statement="Use the west route.", assessment="tentative",
                       supports=[original], challenges=[])
            ts.revise(t, 1, {"impression": old}, impression_refs=[original])
            received = []

            async def respond(packet, _activity, wire):
                self.assertFalse(any(part["kind"] == "image_workspace" for part in packet.manifest["included"]))
                received.append(continuity(wire)["focus"]["workset"]["material"]["impression"])
                metadata = ts.revise(source, 1, {"goal": "Repeat the gauge check."})
                self.assertNotEqual(metadata, original)
                ts.revise(source, 2, {"note": "Gauge reads east."})
                return "Use the route from the workset."

            p.respond = respond
            outcome = await g.submit(invoke(t))
            self.assertEqual(received, [old])
            self.assertEqual(outcome.state, "completed")
            self.assertFalse(outcome.usable)
            self.assertFalse(g.valid(p.calls[-1][0].envelope))
            self.assertFalse(j.items("action"))
            self.assertIsNotNone(j.get("unit", outcome.id).data["presented"])
            self.assertEqual(replay(self.control).checksum(), j.checksum())

        self.drive(run, scheduling=Scheduling(broadcast=False), options=dict(workspace=True))

    def test_same_text_scope_expansion_invalidates_existing_actual_claim(self):
        async def run(j,_,g,p):
            ts=Threads(j)
            src=ts.open("Gauge",delta={"note":"Gambrel reservoir low"})
            support=ts.get(src)[1].ref
            claim_thread=ts.open("Interpretation")
            claim=dict(cue="Gambrel",statement="Gambrel reservoir may be low",
                       assessment="tentative",supports=[support],challenges=[])
            claim_ref=ts.revise(claim_thread,1,{"impression":claim},impression_refs=(support,))
            hidden=ts.open("Private example",delta={"note":"restricted explanation sentinel"},
                           domains=("private",))
            private=ts.get(hidden)[1].ref
            question=ts.open("Gambrel")
            def seen():
                pkt,wire=p.calls[-1]
                cards=continuity(wire).get("image_workspace",[])
                return pkt,cards
            def has_claim(cards):
                return any(c["kind"]=="recall" and c["body"]["seed"]["ref"]==claim_ref
                           and c["body"]["seed"]["kind"]=="impression" for c in cards)
            self.assertTrue((await g.submit(invoke(question))).usable)
            self.assertTrue(has_claim(seen()[1]))
            # Same text and scope, metadata-only revision remains the same evidence.
            ts.revise(src,1,{"goal":"Recheck the gauge"})
            self.assertFalse(impression_stale(j,claim))
            second=await g.submit(invoke(question))
            self.assertTrue(second.usable)
            pkt,cards=seen()
            self.assertTrue(has_claim(cards))
            # Deliberately isolate claim validation from ordinary exact linked
            # record validation: the old supporting ref was no longer presented.
            hit,=[c for c in cards if c["kind"]=="recall" and c["body"]["seed"]["ref"]==claim_ref]
            self.assertNotIn(support,[x["ref"] for x in hit["body"]["linked"]])
            self.assertTrue(g.valid(pkt.envelope))
            # Same string plus a newly private causal source; signed labels expand.
            ts.revise(src,2,{"note":"Gambrel reservoir low"},refs=(private,))
            self.assertIn("private",ts.get(src)[1].domains)
            self.assertEqual(ts.get(claim_thread)[1].ref,claim_ref)
            self.assertFalse(g.valid(pkt.envelope))
            third=await g.submit(invoke(question))
            self.assertTrue(third.usable)
            packet,current=seen()
            self.assertFalse(has_claim(current))
            self.assertNotIn(private,canonical(packet.manifest))
            self.assertNotIn("restricted explanation sentinel",canonical(current))
            self.assertTrue(impression_stale(j,claim))
            updated=ts.get(src)[1].ref
            acknowledged=dict(claim,supports=[support,updated])
            revised=ts.revise(claim_thread,2,{"impression":acknowledged},impression_refs=(updated,))
            # The exact new evidence can be acknowledged in its own restricted
            # scope; it is no longer stale, but ordinary public packets cannot see it.
            self.assertFalse(impression_stale(j,acknowledged))
            self.assertIn("private",ts.get(claim_thread)[1].domains)
            self.assertTrue((await g.submit(invoke(question))).usable)
            last,visible=seen()
            self.assertNotIn(revised,canonical(last.manifest))
            self.assertFalse(has_claim(visible))
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            self.assertFalse(j.items("action") or g.ledger.pending())
        self.drive(run,calls=6,scheduling=Scheduling(image_cognition=True,broadcast=False),options=dict(workspace=True))
