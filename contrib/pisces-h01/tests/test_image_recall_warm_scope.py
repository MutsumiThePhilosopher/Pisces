"""A provider's retained bytes cannot outlive a selected image recall source."""
from dataclasses import replace
import json

from continuity_fixture import AsyncCase, invoke
from deep_fixture import HTTP, chat, profile
from pisces_h01.codec import canonical
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.policy import window
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.providers.increment import read, state_apply
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


class WarmScope(AsyncCase):
    def scenario(self, change_source):
        flash=window(profile(mode="tools",calls=4,buffer_seconds=450))

        async def run(j,t,g,p):
            ts=Threads(j)
            origin=ts.open("Aster estuary",delta={"note":"Aster estuary: historic choice WEST."})
            old_ref=ts.get(origin)[1].ref
            unrelated=ts.open("Unrelated",delta={"note":"A separate subject."})
            focus=ts.open("Aster estuary")
            service=HTTP([chat("Observed first packet.",opaque="prior-provider-private-fixture"),
                          chat("Observed next packet.")])
            g.providers["deepseek"]=DeepSeek(flash,service)
            iv=invoke(focus,body="Choose based on the current estuary evidence.")
            first=await g.submit(iv)
            self.assertTrue(first.usable)
            self.assertIn(old_ref,canonical(service.calls[0]))
            if change_source:
                expected=ts.revise(origin,ts.get(origin)[0].version,
                                   {"note":"Aster estuary: corrected choice EAST."})
            else:
                ts.revise(unrelated,1,{"note":"Separate correction without relation."})
                expected=old_ref

            next_iv=replace(iv,native=dict(iv.native,messages=[*iv.native["messages"],
                       {"role":"user","content":"Confirm the current evidence."}]))
            second=await g.submit(next_iv)
            self.assertTrue(second.usable,second.receipt.reason)
            self.assertEqual(len(service.calls),2)
            previous,current=service.calls
            protocol=second.receipt.wire()["protocol"]
            earlier=read(json.loads(previous["messages"][-1]["content"])["input"][-1])
            view=state_apply(earlier,json.loads(current["messages"][-1]["content"])["input"][-1]
                             )["image_workspace"]
            self.assertTrue(any(expected in x["refs"] for x in view))
            if change_source:
                self.assertNotIn(old_ref,canonical(current))
                self.assertNotIn("historic choice WEST",canonical(current))
                self.assertNotIn("prior-provider-private-fixture",canonical(current))
                self.assertEqual(protocol["rollover"],"recall_source_revised")
                self.assertEqual(protocol["prefix"]["reused_messages"],0)
            else:
                self.assertEqual(current["messages"][:len(previous["messages"])],previous["messages"])
                self.assertIn("prior-provider-private-fixture",canonical(current))
                self.assertGreater(protocol["prefix"]["reused_messages"],0)
                self.assertIsNone(protocol["rollover"])
            self.assertFalse(j.items("action") or g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,profile=flash,calls=4,receive=10000,
                   scheduling=Scheduling(image_cognition=True).window(),options=dict(workspace=True))

    def test_edited_recalled_source_starts_cold_even_when_window_would_fit(self):
        self.scenario(True)

    def test_unrelated_edit_preserves_exact_warm_prefix(self):
        self.scenario(False)

    def test_revision_after_warm_render_fences_old_bytes_before_transport(self):
        flash=window(profile(mode="tools",calls=4,buffer_seconds=450))

        async def run(j,t,g,p):
            ts=Threads(j)
            source=ts.open("Aster estuary",delta={"note":"Aster estuary: final western excerpt."})
            old_ref=ts.get(source)[1].ref
            focus=ts.open("Aster estuary")

            class BeforeTransport(HTTP):
                changed=False

                async def exchange(self,*args):
                    if len(self.calls)==1 and not self.changed:
                        self.changed=True
                        # Render is already done. The new request itself does
                        # not cite this old source; it is in the retained prefix.
                        self.assert_stale_prefix(args[1])
                        ts.revise(source,ts.get(source)[0].version,
                                  {"note":"Former source withdrawn."})
                    return await super().exchange(*args)

                def assert_stale_prefix(self,body):
                    if old_ref.encode() not in body:
                        raise AssertionError("fixture needs the old warm prefix")

            service=BeforeTransport([chat("First turn."),chat("Third turn.")])
            g.providers["deepseek"]=DeepSeek(flash,service)
            iv=invoke(focus)
            first=await g.submit(iv)
            self.assertTrue(first.usable)
            self.assertIn(old_ref,canonical(service.calls[0]))
            ts.revise(focus,ts.get(focus)[0].version,{"topic":"Other study"})
            second=await g.submit(iv)
            self.assertFalse(second.usable)
            self.assertEqual(second.receipt.reason,"egress_changed")
            unit=j.get("unit",second.id,required=True).data
            self.assertNotIn(old_ref,unit["manifest"]["refs"])
            self.assertFalse(unit.get("presented"))
            self.assertEqual(len(service.calls),1)
            third=await g.submit(iv)
            self.assertTrue(third.usable)
            self.assertEqual(len(service.calls),2)
            self.assertNotIn(old_ref,canonical(service.calls[-1]))
            self.assertEqual(third.receipt.wire()["protocol"]["rollover"],"recall_source_revised")
            self.assertFalse(g.ledger.pending())
        self.drive(run,profile=flash,calls=4,receive=10000,
                   scheduling=Scheduling(image_cognition=True).window(),options=dict(workspace=True))
