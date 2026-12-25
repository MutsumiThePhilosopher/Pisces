"""Keep a board-only observation as a note, then read it after owner restart."""

import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
from shlex import quote

from continuity_fixture import AsyncCase, invoke
from test_common_intention import opts
from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import budget, events
from pisces_h01.codec import canonical
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scope import withdrawal_key
from pisces_h01.continuity.threads import Threads
from sandbox.native import Native


QUESTION = "Which independent reading can still support dispatch?"


class BoardNoteLineage(AsyncCase):
    def exercise(self, scoped, related):
        fixed = os.environ.get("PISCES_AE_A_BOARD_NOTE_EXPECT_FIXED") == "1"
        record = dict(scoped=scoped, related_withdrawal=related, candidate_required=fixed)
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        gauge = area / "station.json"
        gauge.write_text(canonical(dict(direction="west")))
        with self.open() as runtime:
            measured = runtime.probe(gauge.name, "direction")
            native = events.verify(self.control, runtime.store.adapter.original(runtime.db, measured))
        reading = f"Verified station direction: {native['payload']['detail']['value']}."

        def options():
            config = opts()
            config["scheduling"] = replace(config["scheduling"], common_projection=scoped, exploration=False)
            return config

        async def run():
            async with self.env(**options()) as (journal, task, gate, provider):
                threads = Threads(journal)
                threads.revise(task, 1, {"topic": "Station dispatch", "open": [QUESTION]})
                other = threads.open("Separate dispatch")
                source = Observation("station.gauge", "reading", 1, journal.clock(), reading, "synthetic",
                                     coverage="covered", threads=(task,), refs=(measured,))
                same = replace(source, segment="other-reading", threads=(other,), refs=())
                await gate.inbox.receive(source)
                await gate.inbox.receive(same)
                ref = journal.get("inbox", source.id, required=True).ref
                unrelated_ref = journal.get("inbox", same.id, required=True).ref
                pin = withdrawal_key(source.source, source.segment)
                unrelated_pin = withdrawal_key(same.source, same.segment)
                shown = {}

                async def acknowledge(_packet, _activity, _wire):
                    return bash("FINAL='Acknowledged the current reading.'")

                async def retain(packet, _activity, wire):
                    self.assertEqual(packet.manifest["shown"], [])
                    self.assertEqual(continuity(wire)["deltas"], [])
                    cards = continuity(wire)["image_workspace"]
                    card, = [c for c in cards if c["kind"] == "observation"]
                    self.assertEqual((card["body"]["source_refs"], card["body"]["content"]), ([ref], reading))
                    self.assertNotIn(unrelated_ref, canonical(cards))
                    part, = [part for part in packet.manifest["included"] if part["kind"] == "image_workspace"]
                    self.assertEqual(part.get("common_projection", False), scoped)
                    self.assertNotIn(unrelated_pin, packet.envelope["readset"])
                    shown.update(card=card["id"], packet=packet.envelope["request"],
                                 pins={key: value for key, value in packet.envelope["readset"].items()
                                       if key in (pin, unrelated_pin)})
                    copy = quote(canonical(dict(note=card["body"]["content"])))
                    return bash(f"printf %s {copy} | continuity keep\nFINAL='Retained the station reading.'")

                acknowledged = await gate.submit(invoke(task))
                self.assertTrue(acknowledged.usable)
                self.assertEqual(provider.calls[0][0].manifest["shown"], [source.id])
                self.assertNotIn("note", threads.get(task)[1].data["material"])
                self.assertFalse(journal.items("action"))
                async with Host(gate, self.native) as host:
                    provider.respond = retain
                    kept = await host.step(task)
                    self.assertEqual((kept.code, kept.finish, kept.errors), (0, "local_final", []))
                    self.assertEqual(shown["pins"], {pin: 0} if fixed else {})
                    saved = threads.get(task)[1]
                    self.assertEqual(saved.data["material"]["note"], reading)
                    self.assertEqual(saved.data.get("note_withdrawals", {}), shown["pins"])
                    self.assertEqual(journal.detail(saved.ref)["facts"]["unit"], shown["packet"])

                    removed = source if related else same
                    deletion = replace(removed, revision=2, phase="deleted", coverage="missing", refs=(),
                                       content="Station observation withdrawn.")
                    await gate.inbox.receive(deletion)
                    self.assertEqual(journal.get("stream", removed.stream, required=True).data["id"], deletion.id)
                    provider.respond = acknowledge
                    self.assertEqual((await host.step(task)).finish, "local_final")
                    self.assertEqual(provider.calls[-1][0].manifest["shown"], [deletion.id] if related else [])
                    self.assertEqual(threads.get(task)[1].ref, saved.ref)
                before_epoch = journal.epoch
                self.assertEqual(replay(self.control).checksum(), journal.checksum())
                record.update(source=ref, unrelated_source=unrelated_ref, gauge=measured, persisted=saved.ref,
                              withdrawal=journal.get("inbox", deletion.id, required=True).ref, **shown)

            meter = self.control.directory / budget.FILENAME
            self.assertTrue(budget.snapshot(self.control.directory)["paused"])
            meter.rename(meter.with_name("first-owner.sqlite"))
            restarted = Native(self.home, resume=True)
            self.addCleanup(restarted.stop)
            async with self.env(journal=Journal(self.control), **options()) as (journal, _, gate, provider), Host(gate, restarted) as host:
                focus = {}

                async def dispatch(packet, _activity, wire):
                    self.assertEqual(packet.manifest["shown"], [])
                    focus.update(continuity(wire)["focus"])
                    material = focus["workset"]["material"]
                    self.assertIn(QUESTION, material["open"])
                    outcome = "west" if material.get("note") == reading else "hold"
                    output = quote(canonical(dict(direction=outcome)))
                    path = quote(str((area / "decision.json").relative_to(self.native.work)))
                    return bash(f"printf %s {output} > {path}\nFINAL='Checked the station decision.'")

                provider.respond = dispatch
                followed = await host.step(task)
                self.assertEqual((followed.code, followed.finish, followed.errors), (0, "local_final", []))
                self.assertGreater(journal.epoch, before_epoch)
                self.assertEqual(Threads(journal).get(task)[1].ref, record["persisted"])
                shell, = [row for row in restarted.rows("shell-output") if row.get("run_id") == followed.run]
                with self.open() as runtime:
                    observed = runtime.probe("decision.json", "direction", refs=(shell["step_id"],))
                    proof = events.verify(self.control, runtime.store.adapter.original(runtime.db, observed))
                expected = "hold" if fixed and related else "west"
                self.assertEqual((proof["payload"]["detail"]["value"], proof["causal_refs"]), (expected, [shell["step_id"]]))
                self.assertEqual(focus.get("note_status"), "source_withdrawn" if fixed and related else None)
                journal.refresh()
                self.assertEqual(replay(self.control).checksum(), journal.checksum())
                record.update(actual=expected, observed=observed, note_status=focus.get("note_status"),
                              before_epoch=before_epoch, after_epoch=journal.epoch, cold_replay=True)

        asyncio.run(asyncio.wait_for(run(), 90))
        if output := os.environ.get("PISCES_AE_A_BOARD_NOTE"):
            with Path(output).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")

    def test_common_related(self):
        self.exercise(False, True)

    def test_common_unrelated(self):
        self.exercise(False, False)

    def test_scoped_related(self):
        self.exercise(True, True)

    def test_scoped_unrelated(self):
        self.exercise(True, False)
