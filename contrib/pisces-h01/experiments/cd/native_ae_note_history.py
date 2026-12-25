"""Verify that the signed explicit history reader honors an ordinary note's source withdrawal."""
from dataclasses import replace
from shlex import quote

from continuity_fixture import AsyncCase
from pisces_h01.codec import canonical
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.recall import experiences
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from sandbox.period_echo import verified_pair
import test_managed_direct as managed_direct
from test_managed_native import bash
from test_workspace import continuity


class NoteHistory(AsyncCase):
    setUp = managed_direct.Direct.setUp

    def test_withdrawn_note_is_absent_from_history_and_fresh_note_is_available(self):
        old = "Estuary track points west."
        new = "Replacement track points east."
        old_source = "station-original"
        new_source = "station-replacement"

        async def scenario(journal, task, gate, provider):
            threads = Threads(journal)
            source = Observation("instrument", old_source, 1, journal.clock(), old, "synthetic", threads=(task,))
            async with Host(gate, self.native) as host:
                await Paired(host, self.store, self.start).poll()
                with self.store.locked():
                    binding = verified_pair(self.store, journal.instance, self.store.verify()["binding"])
                gate.compiler.pair_digest = binding
                await gate.inbox.receive(source)
                async def keep(_packet, _activity, wire):
                    data = continuity(wire)
                    visible, = [row["content"] for row in data["deltas"] if row["phase"] == "final"]
                    return bash(f"printf %s {quote(canonical({'note': visible}))} | continuity keep\nFINAL='Saved.'")

                provider.respond = keep
                self.assertEqual((await host.step(task)).finish, "local_final")
                original = threads.get(task)[1]
                self.assertTrue(original.data["note_withdrawals"])
                profile = gate.grant.backends["codex"]

                def read(query=None):
                    result, refs = experiences(journal, gate.grant, profile, binding, {"query": query} if query else {})
                    return result["revisions"], refs

                prior, refs = read(old)
                self.assertIn(original.ref, refs)
                self.assertEqual(prior[0]["material"]["note"], old)
                touched = self.native.work / "withdrawn-note-effect.txt"
                async def retire_while_presented(packet, _activity, wire):
                    self.assertEqual(continuity(wire)["focus"]["workset"]["material"]["note"], old)
                    for resource, version in original.data["note_withdrawals"].items():
                        self.assertEqual(packet.envelope["readset"][resource], version)
                    await gate.inbox.receive(replace(source, revision=2, phase="deleted", coverage="missing",
                                                     content="The station reading was withdrawn."))
                    return bash("printf west > withdrawn-note-effect.txt\nFINAL='Earlier route still looks valid.'")

                provider.respond = retire_while_presented
                await host.step(task)
                self.assertEqual(journal.get("stream", source.stream, required=True).data["phase"], "deleted")
                self.assertFalse(touched.exists())
                self.assertEqual(threads.focus(task)["note_status"], "source_withdrawn")
                self.assertEqual(threads.get(task)[1].data["material"]["note"], old)
                self.assertEqual(read(old), ([], []))
                visible, _ = read()
                retired, = [row for row in visible if row["step"] == original.ref]
                self.assertEqual(retired["note_status"], "source_withdrawn")
                self.assertNotIn("note", retired["material"])
                self.assertIn("open", retired["material"])

                await gate.inbox.receive(Observation("instrument", new_source, 1, journal.clock(), new,
                                                     "synthetic", threads=(task,)))
                provider.respond = keep
                self.assertEqual((await host.step(task)).finish, "local_final")
                current = threads.get(task)[1]
                self.assertTrue(current.data["note_withdrawals"])
                self.assertTrue(set(original.data["note_withdrawals"]).isdisjoint(current.data["note_withdrawals"]))
                self.assertEqual(read(new)[0][0]["material"]["note"], new)
                self.assertEqual(read(old), ([], []))
                self.assertEqual(replay(self.control).checksum(), journal.checksum())

        self.drive(scenario, paired_dm=True, options=dict(workspace=True),
                   scheduling=Scheduling(exploration=False, broadcast=False))
