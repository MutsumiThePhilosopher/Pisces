"""Paired source-revision replay through one continuously running native owner."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
from shlex import quote

from continuity_fixture import AsyncCase
from test_managed_native import bash
from test_multi_reflections import settings
from test_prediction import file, forecast, result
from test_workspace import continuity

from pisces_h01 import events
from pisces_h01.codec import canonical, millis
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads


TOPIC = "Meridian gauge survey"
PREFIX = TOPIC + ": "


class SustainedSources(AsyncCase):
    def exercise(self, recall):
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        trace = []

        def measured(name, refs=()):
            self.clock.advance(5)
            with self.open() as runtime:
                receipt = runtime.probe(name, "direction", refs=refs)
                measured_event = events.verify(self.control, runtime.store.adapter.original(runtime.db, receipt))
            self.assertEqual(measured_event["producer"], "observer")
            self.assertTrue(measured_event["payload"]["covered"])
            if refs:
                self.assertEqual(measured_event["causal_refs"], list(refs))
            return receipt, measured_event["payload"]["detail"]["value"]

        async def run(journal, first, gate, provider):
            threads = Threads(journal)
            observed = {}
            tasks = {}
            chosen = {}

            def archive(thread):
                current, _ = threads.get(thread)
                threads.transition(thread, current.version, "archived", "finished_stage")

            async def ingest(direction, suffix):
                thread = threads.open(TOPIC)
                name = "station.json"
                (area / name).write_text(canonical({"direction": direction}), encoding="utf-8")
                measurement, reading = measured(name)
                observation = Observation("synthetic.meridian", suffix, 1, journal.clock(), PREFIX + reading,
                                          "synthetic", coverage="covered", threads=(thread,), refs=(measurement,))
                observed[thread] = observation
                await gate.inbox.receive(observation)
                row = journal.get("inbox", observation.id, required=True)
                trace.append(dict(kind="ingest", thread=thread, ref=row.ref, measurement=measurement))
                return thread

            def prepare_action(stage):
                name = stage + ".json"
                thread = threads.open(TOPIC, delta={"open": ["Review the current route."]})
                self.clock.advance(5)
                with self.open() as runtime:
                    prediction = forecast(runtime, file(name, "field", field="direction", equals="west"),
                                          horizon=60_000)
                threads.revise(thread, 1, {"evidence": [prediction]})
                tasks[thread] = stage, name, prediction

            async def respond(packet, _activity, wire):
                frame = continuity(wire)
                thread = frame["thread"]
                if thread in observed:
                    sample = observed[thread]
                    current, = [row for row in frame["deltas"] if row["id"] == sample.id]
                    self.assertIn(sample.id, packet.manifest["shown"])
                    note = quote(canonical({"note": current["content"]}))
                    return bash(f"printf %s {note} | continuity keep\nFINAL='Kept the observed route.'")

                _, name, _ = tasks[thread]
                workspace = frame.get("image_workspace", ())
                notes = [card["body"]["seed"] for card in workspace if card["kind"] == "recall"
                         and not card["body"]["seed"]["truncated"]
                         and card["body"]["seed"]["excerpt"].startswith(PREFIX)]
                self.assertEqual(len(notes), int(recall), workspace)
                direction = notes[0]["excerpt"].removeprefix(PREFIX) if notes else "withheld"
                choice_refs = [note["ref"] for note in notes]
                bindings = {ref for part in packet.manifest["included"] if part["kind"] == "image_workspace"
                            for ref in part.get("recall_sources", {})}
                self.assertTrue(set(choice_refs) <= bindings)
                chosen[thread] = dict(value=direction, sources=choice_refs, request=packet.envelope["request"])
                relative = quote(str((area / name).relative_to(self.native.work)))
                data = quote(canonical({"direction": direction}))
                return bash(f"printf %s {data} > {relative}\nFINAL='Recorded the route review.'")

            old_thread = None
            notes = []

            async def displayed(stretch, ended):
                nonlocal old_thread
                self.assertEqual(stretch.finish, "local_final")
                thread = stretch.thread
                if thread in observed:
                    note = threads.get(thread)[1]
                    self.assertEqual(note.data["material"]["note"], observed[thread].content)
                    trace.append(dict(kind="retain", note=note.ref, thread=thread))
                    notes.append(note.ref)
                    archive(thread)
                    prepare_action("before" if ended == 1 else "after")
                    return

                stage, name, prediction = tasks[thread]
                job, = stretch.jobs
                action = journal.get("action", job, required=True)
                choice = chosen[thread]
                self.assertEqual(choice["sources"], notes[-1:] if recall else [])
                self.assertEqual((action.data["state"], action.data["attempts"], action.data["request"]),
                                 ("finished", 1, choice["request"]))
                shell, = [row for row in self.native.rows("shell-output") if row.get("run_id") == stretch.run]
                readback, actual = measured(name, refs=(shell["step_id"],))
                desired = "west" if stage == "before" else "east"
                self.assertEqual(actual, desired if recall else "withheld")
                with self.open() as runtime:
                    settled = result(runtime, prediction)
                self.assertEqual(settled["evidence"], [readback])
                self.assertEqual(settled["status"], "verified" if actual == "west" else "contradicted")
                # Project the settlement via the owner; this projection also updates the one workspace.
                if owner.projection is not None:
                    await owner.projection
                await owner.project()
                state = gate.dynamics.read()
                node = next(entry for entry in state.nodes if entry.id == thread)
                self.assertEqual(node.prediction_refs, (prediction, settled["id"]))
                feedback = journal.get("cursor", gate.dynamics.id, required=True)
                self.assertIn(settled["id"], journal.events[feedback.ref]["refs"])
                trace.append(dict(kind="effect", stage=stage, choice=choice, action=action.ref, readback=readback,
                                  prediction=prediction, settlement=settled["id"], status=settled["status"],
                                  feedback=feedback.ref, actual=actual))
                archive(thread)
                if stage == "before":
                    revoked = replace(observed[old_thread], revision=2, phase="deleted", refs=(),
                                      coverage="missing", content="Superseded station measurement.")
                    await gate.inbox.receive(revoked)
                    self.assertEqual(threads.focus(old_thread).get("note_status"), "source_withdrawn")
                    row = journal.get("inbox", revoked.id, required=True)
                    trace.append(dict(kind="withdraw", ref=row.ref, old_note=notes[0]))
                    await ingest("east", "updated")

            archive(first)
            old_thread = await ingest("west", "initial")
            provider.respond = respond
            async with Host(gate, self.native) as host:
                owner = Cognition(host, displayed=displayed)
                status = await owner.run()
            self.assertEqual((status["phase"], status["started"], status["ended"]), ("rounds", 4, 4))
            self.assertEqual(status["failures"], [])
            self.assertEqual(len(provider.calls), 4)
            self.assertFalse(provider.external or gate.ledger.pending())
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            trace.append(dict(kind="closed", state=journal.checksum(), rounds=status["ended"]))

        config = settings()
        config["scheduling"] = replace(config["scheduling"], image_recall=recall, exploration=False,
                                       listen_when_idle=True, h02_dynamics=True, workspace_tokens=6400)
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        self.clock.t = millis()

        def monotonic():
            return self.clock() / 1000

        self.drive(run, rounds=4, duration=600_000, rest_ms=0,
                   journal=Journal(self.control, clock=self.clock, monotonic=monotonic),
                   clock={"now": self.clock, "monotonic": monotonic}, **config)
        if output := os.environ.get("PISCES_SUSTAINED_SOURCE_TRACE"):
            with Path(output).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"image_recall": recall, "trace": trace}, sort_keys=True) + "\n")

    def test_current_recall_changes_effect_after_source_revision(self):
        self.exercise(True)

    def test_no_recall_withholds_both_choices(self):
        self.exercise(False)
