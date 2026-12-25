"""Cold replay of a note copied from a different thread's signed recall."""

import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
from shlex import quote

from continuity_fixture import AsyncCase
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


TOPIC = "Meridian gauge survey"
QUESTION = "Which observed route is still current?"


class RecalledNoteLineage(AsyncCase):
    def exercise(self, common, related):
        fixed = os.environ.get("PISCES_AE_A_RECALLED_NOTE_EXPECT_FIXED") == "1"
        record = dict(common=common, related_withdrawal=related, candidate_required=fixed)
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        gauge = area / "meridian.json"
        gauge.write_text(canonical(dict(direction="west")))

        def observe(name, refs=()):
            with self.open() as runtime:
                ref = runtime.probe(name, "direction", refs=refs)
                signed = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
            self.assertTrue(signed["payload"]["covered"])
            return dict(ref=ref, value=signed["payload"]["detail"]["value"], parents=signed["causal_refs"])

        sample = observe(gauge.name)
        reading = f"{TOPIC}: verified direction is {sample['value']}."

        def options():
            config = opts()
            config["options"]["common_attention"] = common
            config["scheduling"] = replace(config["scheduling"], image_recall=True, exploration=False, broadcast=common)
            return config

        def keep(text):
            return bash(f"printf %s {quote(canonical(dict(note=text)))} | continuity keep\nFINAL='Kept the observed direction.'")

        async def run():
            async with self.env(**options()) as (journal, source_task, gate, provider), Host(gate, self.native) as host:
                threads = Threads(journal)
                threads.revise(source_task, 1, {"topic": TOPIC})
                separate = threads.open("Independent shift")
                threads.transition(separate, 1, "archived", "Different recipient")
                source = Observation("station.meridian", "original", 1, journal.clock(), reading, "synthetic",
                                     coverage="covered", threads=(source_task,), refs=(sample["ref"],))
                other = replace(source, segment="other", threads=(separate,), refs=())
                await gate.inbox.receive(source)
                await gate.inbox.receive(other)
                resource = withdrawal_key(source.source, source.segment)
                unrelated = withdrawal_key(other.source, other.segment)

                async def original(_packet, _activity, wire):
                    visible, = [row["content"] for row in continuity(wire)["deltas"] if row["id"] == source.id]
                    self.assertEqual(visible, reading)
                    return keep(visible)

                provider.respond = original
                first = await host.step(source_task)
                self.assertEqual((first.code, first.finish, first.errors), (0, "local_final", []))
                source_note = threads.get(source_task)[1]
                self.assertEqual(source_note.data["note_withdrawals"], {resource: 0})
                self.assertEqual(source_note.data["material"]["note"], reading)
                threads.transition(source_task, threads.get(source_task)[0].version, "archived", "Remember the station survey")
                recipient = threads.open(TOPIC, delta={"open": [QUESTION]})

                async def copy(packet, _activity, wire):
                    context = continuity(wire)
                    self.assertFalse(context["deltas"] or packet.manifest["shown"])
                    recalled, = [item["body"]["seed"] for item in context["image_workspace"]
                                 if item["kind"] == "recall" and item["body"]["seed"]["ref"] == source_note.ref]
                    self.assertEqual((recalled["kind"], recalled["excerpt"], recalled["truncated"]), ("workset", reading, False))
                    part, = [part for part in packet.manifest["included"] if part["kind"] == "image_workspace"]
                    self.assertEqual(part["recall_sources"][source_note.ref], source_task)
                    self.assertNotIn(unrelated, packet.envelope["readset"])
                    pins = {r: v for r, v in packet.envelope["readset"].items() if r == resource}
                    self.assertEqual(pins, {resource: 0} if fixed else {})
                    record.update(copy_request=packet.envelope["request"], pins=pins)
                    return keep(recalled["excerpt"])

                provider.respond = copy
                copied = await host.step(recipient)
                self.assertEqual((copied.code, copied.finish, copied.errors), (0, "local_final", []))
                derived = threads.get(recipient)[1]
                self.assertEqual(derived.data["material"]["note"], reading)
                self.assertEqual(derived.data.get("note_withdrawals", {}), record["pins"])
                self.assertEqual(journal.detail(derived.ref)["facts"]["unit"], copied.units[0])
                removed = source if related else other
                delete = replace(removed, revision=2, phase="deleted", coverage="missing", refs=(),
                                 content="The independent station reading was withdrawn.")
                await gate.inbox.receive(delete)
                self.assertEqual(journal.get("stream", removed.stream, required=True).data["id"], delete.id)
                old_epoch = journal.epoch
                self.assertEqual(replay(self.control).checksum(), journal.checksum())
                record.update(source_note=source_note.ref, derived_note=derived.ref, source_readback=sample["ref"],
                              withdrawal=journal.get("inbox", delete.id, required=True).ref, before_epoch=old_epoch)

            meter = self.control.directory / budget.FILENAME
            self.assertTrue(budget.snapshot(self.control.directory)["paused"])
            meter.rename(meter.with_name("original-owner.sqlite"))
            restarted = Native(self.home, resume=True)
            self.addCleanup(restarted.stop)
            async with self.env(journal=Journal(self.control), **options()) as (journal, _, gate, provider), Host(gate, restarted) as host:
                threads = Threads(journal)
                self.assertGreater(journal.epoch, old_epoch)
                self.assertEqual(threads.get(source_task)[1].ref, record["source_note"])
                self.assertEqual(threads.get(recipient)[1].ref, record["derived_note"])
                original_status = threads.focus(source_task).get("note_status")
                self.assertEqual(original_status, "source_withdrawn" if related else None)
                cold_focus = {}

                async def dispatch(packet, _activity, wire):
                    self.assertEqual(packet.manifest["shown"], [])
                    cold_focus.update(continuity(wire)["focus"])
                    material = cold_focus["workset"]["material"]
                    self.assertIn(QUESTION, material["open"])
                    direction = "west" if material.get("note") == reading else "hold"
                    output = quote(canonical(dict(direction=direction)))
                    path = quote(str((area / "decision.json").relative_to(self.native.work)))
                    return bash(f"printf %s {output} > {path}\nFINAL='Checked the archived survey.'")

                provider.respond = dispatch
                final = await host.step(recipient)
                self.assertEqual((final.code, final.finish, final.errors), (0, "local_final", []))
                shell, = [row for row in restarted.rows("shell-output") if row.get("run_id") == final.run]
                proof = observe("decision.json", (shell["step_id"],))
                expected = "hold" if fixed and related else "west"
                self.assertEqual((proof["value"], proof["parents"]), (expected, [shell["step_id"]]))
                self.assertEqual(cold_focus.get("note_status"), "source_withdrawn" if fixed and related else None)
                journal.refresh()
                self.assertEqual(replay(self.control).checksum(), journal.checksum())
                record.update(actual=proof["value"], observed=proof["ref"], after_epoch=journal.epoch, cold_replay=True,
                              original_status=original_status, derived_status=cold_focus.get("note_status"))

        asyncio.run(asyncio.wait_for(run(), 90))
        if output := os.environ.get("PISCES_AE_A_RECALLED_NOTE"):
            with Path(output).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")

    def test_legacy_related(self):
        self.exercise(False, True)

    def test_legacy_unrelated(self):
        self.exercise(False, False)

    def test_common_related(self):
        self.exercise(True, True)

    def test_common_unrelated(self):
        self.exercise(True, False)
