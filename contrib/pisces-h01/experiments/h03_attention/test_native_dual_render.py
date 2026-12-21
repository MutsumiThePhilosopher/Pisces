"""Measure shared/image duplicate native presentation, no live route."""
import json
from contextlib import nullcontext
from unittest.mock import patch

import test_managed_direct as direct_fixture
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.increment import state_apply, state_delta, write
from pisces_h01.continuity.workspace import optional

from native_sources import observed, snapshot
from shared_wire_trial import install_shared_wire_trial
from test_native_sources import AsyncCase, Scheduling, Threads, invoke


class NativeDualRender(AsyncCase):
    setUp = direct_fixture.Direct.setUp
    post = direct_fixture.Direct.post

    def test_same_native_card_is_present_in_both_layers(self):
        self.exercise("baseline")

    def test_exact_alias_preserves_shared_provenance_and_workset(self):
        self.exercise("alias")

    def test_stale_alias_rejected_after_board_revision(self):
        self.exercise("stale")

    def test_without_image_presentation_keeps_shared_wire_body(self):
        self.exercise("fallback")

    def exercise(self, arm):
        async def run(j, tid, gate, provider):
            threads = Threads(j)
            threads.revise(tid, 1, {"note": "Retain this stable comparison."})
            _, work = threads.get(tid)
            async with Host(gate, self.native) as host:
                paired = Paired(host, self.store, self.start, route=lambda _: ((tid,), ()))
                ticket = self.post("What did the gauge show?")
                self.assertEqual(await paired.poll(), ticket)
            reply = j.get("reply", ticket, required=True).data
            self.assertEqual(reply["author"], tid)
            source, = snapshot(j, (reply["source"],)).values()
            card = optional("coverage_gap", {"reading": "native reading"},
                            [work.ref], j.clock(), .9)
            board = gate.compiler.workspace
            collected = ([card], "normal", 4, 10000, [], 0)

            async def replace_board(packet, activity, wire):
                with patch.object(board, "_collect", return_value=([], "normal", 4, 10000, [], 0)):
                    board.refresh()
                return "a complete result"

            if arm == "stale":
                provider.respond = replace_board
            hook = nullcontext() if arm == "baseline" else install_shared_wire_trial(gate.compiler)
            frame = gate.image_cognition.frame
            image_capacity = (patch.object(gate.image_cognition, "frame", side_effect=lambda inv, profile:
                                            frame(inv, profile, slots=0))
                              if arm == "fallback" else nullcontext())
            with patch.object(board, "_collect", return_value=collected), hook, image_capacity:
                out = await gate.submit(invoke(tid))
            self.assertEqual(out.usable, arm != "stale", out.receipt.reason)
            self.assertIsNotNone(observed(j, out.id, (source,)))
            packet, wire = provider.calls[-1]
            self.assertEqual(packet.manifest["first_reply"]["ticket"], ticket)
            payload = json.loads(wire["messages"][-1]["content"].split("\n", 1)[1])
            if arm == "fallback":
                self.assertNotIn("image_workspace", payload)
                shared, = [row for row in packet.manifest["included"]
                           if row["kind"] == "shared_workspace"]
                self.assertNotIn("wire_alias", shared)
                self.assertEqual(payload["shared_workspace"][0]["data"], card["_data"])
                self.assertEqual(payload["shared_working_memory"][0]["work_ref"], work.ref)
                return
            image, = [row for row in packet.manifest["included"]
                      if row["kind"] == "image_workspace"]
            shared, = [row for row in packet.manifest["included"]
                       if row["kind"] == "shared_workspace"]
            native, = image["native_cards"]
            self.assertEqual(native["id"], card["id"])
            self.assertEqual((shared["view"]["card"], shared["view"]["card_ref"]),
                             (native["id"], native["ref"]))
            self.assertTrue({source.input_ref, work.ref, native["ref"]} <= set(shared["refs"]))
            image_item, = [row for row in payload["image_workspace"]
                           if row["refs"] == [native["ref"]]]
            self.assertEqual(image_item["body"], dict(card["_data"], source_refs=[work.ref]))
            if arm == "baseline":
                shared_item, = payload["shared_workspace"]
                self.assertEqual((shared_item["id"], shared_item["ref"]),
                                 (native["id"], native["ref"]))
                self.assertEqual(shared_item["data"], card["_data"])
                self.assertNotIn("wire_alias", shared)
                # Exercise actual warm-prefix delta codec when the next view
                # omits the repeated table; it must not silently inherit it.
                next_payload = {k: v for k, v in payload.items() if k != "shared_workspace"}
                restored = state_apply(payload, write(state_delta(payload, next_payload)))
                self.assertEqual(restored, next_payload)
            else:
                self.assertNotIn("shared_workspace", payload)
                self.assertEqual(shared["wire_alias"], "image_workspace")
            self.assertEqual(payload["shared_working_memory"][0]["work_ref"], work.ref)
            self.assertEqual(payload["shared_working_memory"][0]["material"]["note"],
                             "Retain this stable comparison.")
            self.assertFalse(j.items("action") or self.native.rows("reply_claim"))
            self.assertFalse(any(method == "chat.postMessage" for method, _ in self.web.calls))

        self.drive(run, paired_dm=True, duration=240000, options={"workspace": True},
                   scheduling=Scheduling(shared_mind=True, unified_agency=True,
                                         image_cognition=True))
