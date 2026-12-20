"""Actual signed memory route: query -> record -> typed bridge -> evidence."""
from continuity_fixture import AsyncCase, invoke
from pisces_h01.codec import canonical
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from test_workspace import continuity


class GatewayRecall(AsyncCase):
    def scenario(self, *, connected=True, revise=False, long=False):
        async def run(j,t,g,p):
            threads=Threads(j)
            note="Instrument latch setting: west socket" + ("。试验日志" * 170 if long else "")
            leaf=threads.open("Material four",delta={"note":note})
            leaf_ref=threads.get(leaf)[1].ref
            bridge=threads.open("Field engineer",delta={"note":"An overnight calibration record."})
            if connected:
                threads.revise(bridge,1,{"impression":dict(cue="calibration",
                    statement="The instrument latch follows the archived check.",
                    assessment="tentative",supports=[leaf_ref],challenges=[])},
                    impression_refs=[leaf_ref])
            bridge_ref=threads.get(bridge)[1].ref
            seed=threads.open("Prior inspection")
            seed_ref=threads.revise(seed,1,{"impression":dict(cue="aster gulf",
                statement="The field engineer documented the relevant subsystem.",
                assessment="tentative",supports=[bridge_ref],challenges=[])},
                impression_refs=[bridge_ref])
            threads.open("Nearby unrelated log",delta={"note":"aster gulf index entry with no evidence path: east socket."})
            question=threads.open("aster gulf")

            observed=[]
            async def offline(pkt,activity,req):
                items=continuity(req).get("image_workspace",[])
                found=[card for card in items if card["kind"]=="recall"
                       and card["body"]["seed"]["ref"]==seed_ref]
                self.assertEqual(len(found),1,items)
                view=found[0]
                observed.append(view)
                manifest,=[x for x in pkt.manifest["included"] if x["kind"]=="image_workspace"]
                self.assertEqual(manifest["recall_sources"][seed_ref],seed)
                self.assertEqual(manifest["recall_sources"][bridge_ref],bridge)
                if long:
                    self.assertNotIn(leaf_ref,manifest["recalls"])
                if connected and len(observed)==1:
                    self.assertIn(leaf_ref,view["refs"])
                    self.assertEqual(manifest["recall_sources"][leaf_ref],leaf)
                    self.assertEqual(view["body"]["paths"][-1],
                        dict(source=bridge_ref,target=leaf_ref,via_claim=bridge_ref,
                             relation="supports",hop=2))
                    self.assertIn("west socket",canonical(view))
                else:
                    self.assertNotIn(leaf_ref,canonical(view))
                    self.assertNotIn("west socket",canonical(view))
                self.assertNotIn("east socket",canonical(view))
                self.assertIn("east socket",canonical(items))
                if revise and len(observed)==1:
                    # Update the leaf, not the prompt or intermediate workset.
                    threads.revise(leaf,threads.get(leaf)[0].version,
                                   {"note":"Instrument latch setting changed; check manual."})
                return "west socket" if any(
                    "west socket" in x["excerpt"] for x in view["body"]["linked"]) else "unknown"

            p.respond=offline
            outcome=await g.submit(invoke(question,body="What was the field engineer's setting?"))
            self.assertEqual(outcome.receipt.response,"west socket" if connected else "unknown")
            self.assertEqual(outcome.usable,not revise)
            if revise:
                return_value=await g.submit(invoke(question,body="What was the field engineer's setting?"))
                self.assertTrue(return_value.usable)
                self.assertEqual(return_value.receipt.response,"unknown")
            self.assertFalse(j.items("action") or j.items("reply"))
            self.assertEqual(replay(self.control).checksum(),j.checksum())

        self.drive(run,scheduling=Scheduling(image_cognition=True,broadcast=False),
                   options=dict(workspace=True))

    def test_recall_reaches_two_signed_sources(self):
        self.scenario()

    def test_link_removal_cannot_guess_from_nearby_material(self):
        self.scenario(connected=False)

    def test_leaf_revision_during_dispatch_blocks_and_changes_next_recall(self):
        self.scenario(revise=True)

    def test_excerpt_is_fenced_after_leaf_revision_but_never_a_full_citation(self):
        self.scenario(revise=True,long=True)

    def test_unshown_support_revision_invalidates_a_shown_impression(self):
        async def run(j,t,g,p):
            ts=Threads(j)
            provenance={}
            for i in range(3):
                tid=ts.open("Log %d" % i, delta={"note":"Independent sample number %d." % i})
                provenance[ts.get(tid)[1].ref]=tid
            tip=ts.open("Earliest synthesis")
            refs=list(provenance)
            ref=ts.revise(tip,1,{"impression":dict(cue="aster gulf",statement="Three measurements agree.",
                          assessment="tentative",supports=refs,challenges=[])},impression_refs=refs)
            question=ts.open("aster gulf")
            async def provider(pkt,*_):
                manifest,=[x for x in pkt.manifest["included"] if x["kind"]=="image_workspace"]
                self.assertEqual(manifest["recall_claims"][ref],tip)
                self.assertNotIn(refs[2],manifest["refs"])
                missing=provenance[refs[2]]
                ts.revise(missing,ts.get(missing)[0].version,{"note":"Withdrawn measurement."})
                return "Previously the three measurements agreed."
            p.respond=provider
            answer=await g.submit(invoke(question))
            self.assertEqual(answer.state,"completed")
            self.assertFalse(answer.usable)
        self.drive(run,scheduling=Scheduling(image_cognition=True,broadcast=False),
                   options=dict(workspace=True))
