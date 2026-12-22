"""Validate which memory versions actually cross each native image request."""
import json

from test_native_sources import (
    MIXED,
    AsyncCase,
    Provider,
    Scheduling,
    Threads,
    companion,
    invoke,
)


class ImageRecallJoin(AsyncCase):
    def test_two_backend_projection_drops_only_the_revised_memory(self):
        peer = Provider(companion(6, "synthetic"))

        async def run(j, _, gate, terra):
            threads = Threads(j)
            changing = threads.open("tidal gauge", delta={"note": "tidal gauge direction: WEST."})
            retained = threads.open("tidal gauge", delta={"note": "tidal gauge temperature: 17 C."})
            before = threads.get(changing)[1].ref
            stable = threads.get(retained)[1].ref

            async def work(adapter, label):
                question = threads.open("tidal gauge", delta={"goal": "Compare tidal gauge readings"})
                outcome = await gate.submit(invoke(question, preferred_backend=label))
                self.assertTrue(outcome.usable, outcome.receipt.reason)
                packet, _ = adapter.calls[-1]
                req = packet.validate(adapter.profile)
                shown = json.loads(req["messages"][-1]["content"].split("\n", 1)[1])
                cards = [row for row in shown["image_workspace"] if row["kind"] == "recall"]
                seeds = {row["body"]["seed"]["ref"] for row in cards}
                manifests = [m for m in packet.manifest["included"] if m["kind"] == "image_workspace"]
                self.assertEqual(len(manifests), 1)
                self.assertTrue(seeds <= set(manifests[0]["refs"]))
                self.assertTrue(j.get("unit", outcome.id, required=True).data["presented"])
                return seeds, shown

            for adapter, label in ((terra, "codex"), (peer, "deepseek")):
                seeds, frame = await work(adapter, label)
                self.assertTrue({before, stable} <= seeds)
                self.assertIn("direction: WEST", json.dumps(frame))
            revised = threads.revise(changing, 1, {"note": "tidal gauge direction: EAST."})
            for adapter, label in ((terra, "codex"), (peer, "deepseek")):
                seeds, frame = await work(adapter, label)
                self.assertTrue({revised, stable} <= seeds)
                self.assertNotIn(before, json.dumps(frame))
                self.assertNotIn("direction: WEST", json.dumps(frame))
                self.assertIn("direction: EAST", json.dumps(frame))
            self.assertEqual((len(terra.calls), len(peer.calls)), (2, 2))
        self.drive(run, calls=8, paired_dm=True, policy_version=MIXED,
                   scheduling=Scheduling(image_cognition=True),
                   options={"workspace": True}, extra=(peer,))
