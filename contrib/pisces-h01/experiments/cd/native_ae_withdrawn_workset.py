"""Follow a withdrawn Inbox reading through signed worksets and cold dispatch."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import re
from shlex import quote

from continuity_fixture import AsyncCase
from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import budget
from pisces_h01.codec import canonical
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from sandbox.native import Native


QUESTION = "Which independent observation remains valid?"
READING = re.compile(r"Independent station reading points (east|west)\.")
ROUTE = re.compile(r"Verified route: (east|west)\.")
HOLD = "Independent route remains unresolved."


class WithdrawnWorkset(AsyncCase):
    def arm(self, variant):
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        direction = "east" if variant == "carried" else "west"
        derived = f"Verified route: {direction}."
        reiterated = derived + " Recorded again from the current workset."
        gauge = area / "gauge.json"
        gauge.write_text(canonical({"direction": direction}) + "\n")
        source = self.native.append("observation", source="synthetic-instrument", content=f"Gauge points {direction}")
        with self.open() as runtime:
            measurement = runtime.probe("gauge.json", "direction", refs=(source,))
        record = dict(variant=variant, measurement=measurement,
                      expected="west" if variant == "unrelated" else "hold")
        scheduling = Scheduling(exploration=False, broadcast=False)
        options = dict(scheduling=scheduling, options=dict(workspace=True), rounds=3)

        async def step(cognition):
            cognition.until_rest = cognition.controls.monotonic()
            await cognition.opportunity()
            self.assertIsNotNone(cognition.foreground)
            result = await cognition.foreground
            await cognition.finish()
            self.assertEqual((result.code, result.finish, result.errors), (0, "local_final", []))
            return result

        async def run():
            async with self.env(**options) as scope, Host(scope[2], self.native) as host:
                journal, task, gate, provider = scope
                cognition = Cognition(host)
                host.authorize = cognition.authorize
                threads = Threads(journal)
                threads.revise(task, 1, {"topic": "Gauge review", "open": [QUESTION]})
                other = threads.open("Unrelated shift report")
                threads.transition(other, 1, "archived", "Separate task")
                original = Observation("synthetic-gauge", "primary", 1, journal.clock(),
                                       f"Independent station reading points {direction}.", "synthetic",
                                       coverage="covered", threads=(task,), refs=(measurement,))
                unrelated = Observation("synthetic-gauge", "secondary", 1, journal.clock(), "A separate shift ended.",
                                        "synthetic", coverage="covered", threads=(other,))
                await gate.inbox.receive(original)
                await gate.inbox.receive(unrelated)

                async def keep(_packet, _activity, wire):
                    visible = continuity(wire)
                    prior = visible["focus"]["workset"]["material"].get("note", "")
                    route = ROUTE.fullmatch(prior)
                    if route:
                        note = f"{route[0]} Recorded again from the current workset."
                    else:
                        observed, = [match for item in visible["deltas"]
                                     if (match := READING.fullmatch(item.get("content", ""))) is not None]
                        note = f"Verified route: {observed[1]}."
                    payload = quote(canonical({"note": note}))
                    return bash(f"printf %s {payload} | continuity keep\nFINAL='Retained the working route.'")

                provider.respond = keep
                first = await step(cognition)
                presented = provider.calls[0][0].manifest["shown"]
                self.assertEqual(presented, [original.id])
                saved = threads.get(task)[1]
                self.assertEqual(saved.data["material"]["note"], derived)
                self.assertEqual(journal.detail(saved.ref)["facts"]["unit"], first.units[0])
                record.update(first=first.units[0], original=original.id, source_presented=presented, saved=saved.ref,
                              first_readset=provider.calls[0][0].envelope["readset"], kept_versions=saved.data["versions"])
                if variant == "carried":
                    second = await step(cognition)
                    self.assertEqual(provider.calls[1][0].manifest["shown"], [])
                    copied = threads.get(task)[1]
                    self.assertEqual(copied.data["material"]["note"], reiterated)
                    self.assertEqual(journal.detail(copied.ref)["facts"]["unit"], second.units[0])
                    record.update(carried=copied.ref, carry_unit=second.units[0])

                withdrawn = unrelated if variant == "unrelated" else original
                deletion = replace(withdrawn, revision=2, phase="deleted", coverage="missing", refs=(),
                                   content="The signed observation was withdrawn.")
                await gate.inbox.receive(deletion)
                stream = journal.get("stream", withdrawn.stream, required=True)
                self.assertEqual(stream.data["id"], deletion.id)
                self.assertEqual(stream.data["phase"], "deleted")
                record.update(withdrawn=withdrawn.id, deletion=deletion.id, withdrawn_head=stream.ref)
                kept = threads.get(task)[1].ref

                async def acknowledge(_packet, _activity, _wire):
                    return bash("FINAL='Input receipt acknowledged.'")

                provider.respond = acknowledge
                ack = await step(cognition)
                ack_packet = provider.calls[-1][0]
                self.assertEqual(deletion.id in ack_packet.manifest["shown"], variant != "unrelated")
                self.assertEqual(threads.get(task)[1].ref, kept)
                record.update(acknowledged=ack_packet.manifest["shown"], ack_request=ack.units[0])
                if variant == "explicit_repair":
                    current = threads.get(task)[0]
                    deletion_row = journal.get("inbox", deletion.id, required=True)
                    repaired = threads.revise(task, current.version, {"note": HOLD}, refs=(deletion_row.ref,))
                    record["repair"] = repaired
                record["before_cold"] = threads.get(task)[1].ref
                record["epoch_before"] = journal.epoch
                self.assertEqual(replay(self.control).checksum(), journal.checksum())

            cap = self.control.directory / budget.FILENAME
            self.assertTrue(budget.snapshot(self.control.directory)["paused"])
            cap.rename(cap.with_name("closed-1.sqlite"))
            native = Native(self.home, resume=True)
            self.addCleanup(native.stop)
            async with self.env(journal=Journal(self.control), **options) as scope, Host(scope[2], native) as host:
                journal, extra, _gate, provider = scope
                cognition = Cognition(host)
                host.authorize = cognition.authorize
                threads = Threads(journal)
                threads.transition(extra, 1, "archived", "Fixture setup")
                self.assertEqual(threads.get(task)[1].ref, record["before_cold"])
                self.assertGreater(journal.epoch, record["epoch_before"])
                path = area / "dispatch.json"

                async def dispatch(_packet, _activity, wire):
                    material = continuity(wire)["focus"]["workset"]["material"]
                    route = ROUTE.match(material.get("note", ""))
                    destination = route[1] if route else "hold"
                    command = f"printf %s {quote(canonical({'destination': destination}))} > "
                    return bash(command + quote(str(path.relative_to(self.native.work))) + "\nFINAL='Dispatch checked.'")

                provider.respond = dispatch
                outcome = await step(cognition)
                packet, wire = provider.calls[0]
                material = continuity(wire)["focus"]["workset"]["material"]
                self.assertEqual(packet.envelope["thread"], task)
                self.assertIn(QUESTION, material["open"])
                self.assertNotIn(withdrawn.id, packet.manifest["shown"])
                self.assertNotIn(deletion.id, packet.manifest["shown"])
                actual = json.loads(path.read_text())["destination"]
                output, = [item for item in native.rows("shell-output") if item.get("run_id") == outcome.run]
                with self.open() as runtime:
                    observed = runtime.probe("dispatch.json", "destination", refs=(output["step_id"],))
                    signed = runtime.db.execute("SELECT refs FROM events WHERE id = ?", (observed,)).fetchone()
                    self.assertIn(output["step_id"], json.loads(signed["refs"]))
                journal.refresh()
                self.assertEqual(replay(self.control).checksum(), journal.checksum())
                record.update(actual=actual, note_presented=material.get("note"), observed=observed,
                              cold_request=packet.envelope["request"], epoch_after=journal.epoch,
                              cold_replay=True, agrees=actual == record["expected"])
                if variant in ("unrelated", "explicit_repair"):
                    self.assertTrue(record["agrees"])

        asyncio.run(asyncio.wait_for(run(), timeout=90))
        if path := os.environ.get("PISCES_AE_WITHDRAWN_WORKSET_EVIDENCE"):
            with Path(path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")

    def test_direct_withdrawal(self):
        self.arm("direct")

    def test_unrelated_withdrawal(self):
        self.arm("unrelated")

    def test_carried_workset(self):
        self.arm("carried")

    def test_explicit_repair(self):
        self.arm("explicit_repair")
