"""Check that a note derived from native recall keeps its exact source version."""

from dataclasses import replace
from shlex import quote

from continuity_fixture import AsyncCase
from test_managed_native import bash
from test_multi_reflections import settings
from test_workset_keep_inputs import keep
from test_workspace import continuity

from pisces_h01.codec import canonical
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads


class CombinedNoteLineage(AsyncCase):
    def test_recalled_bound_note_preserves_exact_source_across_an_ordinary_edit(self):
        topic = "Meridian gauge survey"
        text = f"{topic}: observed route west."

        async def run(journal, base, gate, provider):
            threads = Threads(journal)

            def archive(tid):
                thread, _ = threads.get(tid)
                threads.transition(tid, thread.version, "archived", "Completed local stage")

            archive(base)
            source = threads.open(topic)
            other = threads.open("Independent station survey")
            observation = Observation("synthetic.meridian.station", "primary", 1, self.clock(), text,
                                      "synthetic", threads=(source,), coverage="covered")
            unrelated = replace(observation, segment="unrelated", threads=(other,))
            await gate.inbox.receive(observation)
            await gate.inbox.receive(unrelated)
            archive(other)

            async def bind(_packet, _activity, wire):
                presented, = [row for row in continuity(wire)["deltas"] if row["id"] == observation.id]
                return bash(keep(presented["content"], [presented["id"]]) + "\nFINAL='Kept the current reading.'")

            async with Host(gate, self.native) as host:
                provider.respond = bind
                first = await host.step(source)
                self.assertEqual((first.finish, first.code, first.errors), ("local_final", 0, []))
                original = threads.get(source)[1]
                self.assertEqual(original.data["note_observations"], {observation.stream: observation.id})
                archive(source)
                derived = threads.open(topic)

                async def consume(packet, _activity, wire):
                    context = continuity(wire)
                    self.assertEqual(context["deltas"], [])
                    cards = [card for card in context["image_workspace"] if card["kind"] == "recall"]
                    shown, = [card["body"]["seed"] for card in cards if card["body"]["seed"]["ref"] == original.ref]
                    self.assertFalse(shown["truncated"])
                    self.assertTrue(any(part.get("recall_sources", {}).get(original.ref) == source
                                        for part in packet.manifest["included"]))
                    proposal = quote(canonical(dict(note=shown["excerpt"])))
                    return bash(f"printf %s {proposal} | continuity keep\nFINAL='Kept the recalled reading.'")

                provider.respond = consume
                second = await host.step(derived)
                self.assertEqual((second.finish, second.code, second.errors), ("local_final", 0, []))
                descendant = threads.get(derived)[1]
                self.assertEqual(descendant.data["note_observations"], {observation.stream: observation.id})
                self.assertIn(text, threads.focus(derived)["workset"]["material"]["note"])
                await gate.inbox.receive(replace(unrelated, revision=2, phase="edited"))
                self.assertIn("note", threads.focus(derived)["workset"]["material"])

                await gate.inbox.receive(replace(observation, revision=2, phase="edited"))
                self.assertTrue(threads.focus(source)["note_withheld"])
                self.assertTrue(threads.focus(derived).get("note_withheld"),
                                "A same-text correction retired the original but left its descendant current.")
                restored = replay(self.control)
                self.assertTrue(Threads(restored).portable(derived)["note_withheld"])
                self.assertEqual(restored.checksum(), journal.checksum())
                self.assertFalse(gate.ledger.pending())

        config = settings()
        config["scheduling"] = replace(config["scheduling"], image_recall=True, exploration=False,
                                       workspace_tokens=6400)
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"

        def monotonic():
            return self.clock() / 1000

        self.drive(run, rounds=3, duration=600000, clock=dict(now=self.clock, monotonic=monotonic),
                   journal=Journal(self.control, clock=self.clock, monotonic=monotonic), **config)
