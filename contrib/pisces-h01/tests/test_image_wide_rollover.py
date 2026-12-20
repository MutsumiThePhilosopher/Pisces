"""Capacity-driven cold rebuild retains only current material and evidence."""
from dataclasses import replace
import json
import os
from pathlib import Path

from continuity_fixture import AsyncCase, invoke
from deep_fixture import HTTP, chat, profile
from test_image_provider_wire import image_view
from test_window_ladder import label, workload
from pisces_h01 import meter
from pisces_h01.codec import canonical
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.policy import window
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


class ImageWideRollover(AsyncCase):
    def scenario(self, change_source):
        flash = window(profile(mode="tools", calls=4, buffer_seconds=450))
        retired = [label() for _ in range(3)]
        current = [label() for _ in range(3)]
        superseded_note, corrected_note, old_opaque = [label() for _ in range(3)]

        async def run(j, t, g, p):
            threads = Threads(j)
            source = threads.open("tidal catalogue", delta={
                "note": "tidal catalogue superseded reading " + superseded_note})
            old_ref = threads.get(source)[1].ref
            focus = threads.open("tidal catalogue")
            service = HTTP([chat("First reading received.", opaque=old_opaque),
                            chat("Replacement reading received.", opaque="next-fixture-opaque")])
            engine = g.providers["deepseek"] = DeepSeek(flash, service)
            iv = invoke(focus, body=workload("deepseek", 512, retired))
            first = await g.submit(iv)
            self.assertTrue(first.usable, first.receipt.reason)

            def check(index, anchors, ref):
                frame = service.calls[index]
                view = image_view(json.loads(frame["messages"][-1]["content"]))
                self.assertTrue(any(c["kind"] == "recall" and ref in c["refs"] for c in view))
                wire = canonical(frame)
                self.assertTrue(all(wire.count(x) == 1 for x in anchors))
                self.assertGreater(len(wire.encode()), 1024 * 1024)
                return wire

            first_raw = check(0, retired, old_ref)
            self.assertIn(superseded_note, first_raw)
            correction = (threads.revise(source, threads.get(source)[0].version,
                          {"note": "tidal catalogue independently corrected " + corrected_note})
                          if change_source else old_ref)
            second = await g.submit(replace(iv, native=dict(iv.native, messages=[
                {"role": "user", "content": workload("deepseek", 512, current)}])))
            self.assertTrue(second.usable, second.receipt.reason)
            self.assertEqual(len(service.calls), 2)
            self.assertFalse(service.failure)

            repaired = check(1, current, correction)
            self.assertIn(corrected_note if change_source else superseded_note, repaired)
            expected_absent=[*retired,old_opaque]+([old_ref,superseded_note] if change_source else [])
            self.assertTrue(all(x not in repaired for x in expected_absent))
            protocol = second.receipt.wire()["protocol"]
            why="recall_source_revised" if change_source else "context_boundary"
            self.assertEqual(protocol["rollover"], why)
            self.assertEqual(protocol["prefix"]["previous"]["reason"], why)
            self.assertEqual(protocol["prefix"]["reused_messages"], 0)
            self.assertEqual(protocol["input_kind"], "cold")
            self.assertGreater(protocol["capacity"]["safe_total_tokens"], meter.TARGET * .95)
            self.assertTrue(protocol["capacity"]["fits"])
            self.assertEqual(len(engine.transcripts), 1)
            self.assertFalse(g.ledger.pending() or j.items("action") or j.items("reply"))
            self.assertEqual(replay(self.control).checksum(), j.checksum())
            if folder := os.environ.get("H01_EVIDENCE"):
                (Path(folder) / f"image-wide-rollover-{why}.json").write_text(canonical(dict(
                    estimated_only=True, provider_calls=len(service.calls), type=protocol["rollover"],
                    new_wire_bytes=len(repaired.encode()), prior_wire_bytes=len(first_raw.encode()),
                    safe_total_tokens=protocol["capacity"]["safe_total_tokens"],
                    retained_current_recall=True, absent_replaced_recall=change_source,
                    absent_old_protocol_reasoning=True, reused_messages=0))+"\n")

        self.drive(run, profile=flash, calls=4, receive=10000,
                   scheduling=Scheduling(image_cognition=True).window(), options=dict(workspace=True))

    def test_capacity_rolls_with_unchanged_citable_recall(self):
        self.scenario(False)

    def test_revision_rolls_before_fitting_or_sending_the_old_context(self):
        self.scenario(True)
