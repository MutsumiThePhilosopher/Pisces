"""Trace a signed source through recall, an effect, H02 feedback and revision."""

from dataclasses import replace
import json
import os
from pathlib import Path
from shlex import quote

from continuity_fixture import AsyncCase
from test_managed_native import bash
from test_multi_reflections import settings
from test_prediction import file, forecast, item, result
from test_workspace import continuity

from pisces_h01 import events
from pisces_h01.codec import canonical
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scope import withdrawal_key
from pisces_h01.continuity.threads import Threads


TOPIC = "Meridian gauge survey"
OTHER = "Juniper rainfall audit"
QUESTION = "Which observed route is current?"
SOURCE = "synthetic.meridian.station"


class SourceFeedbackReuse(AsyncCase):
    def exercise(self, related):
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        evidence = {"related_withdrawal": related}

        def observe(name, refs=()):
            with self.open() as runtime:
                ref = runtime.probe(name, "direction", refs=refs)
                signed = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
            self.assertEqual((signed["producer"], signed["payload"]["covered"]), ("observer", True))
            if refs:
                self.assertEqual(signed["causal_refs"], list(refs))
            return ref, signed["payload"]["detail"]["value"]

        def measure(name, value):
            (area / name).write_text(canonical(dict(direction=value)))
            self.clock.advance(5)
            return observe(name)

        async def run(journal, base, gate, provider):
            threads = Threads(journal)
            threads.transition(base, 1, "archived", "Unrelated setup")

            def archive(tid):
                thread = threads.get(tid)[0]
                threads.transition(tid, thread.version, "archived", "Completed local stage")

            async with Host(gate, self.native) as host:
                async def note(topic, segment, measurement):
                    source, reading = measurement
                    tid = threads.open(topic)
                    content = f"{topic}: observed route {reading}."
                    received = Observation(SOURCE, segment, 1, journal.clock(), content, "synthetic",
                                           coverage="covered", threads=(tid,), refs=(source,))
                    await gate.inbox.receive(received)
                    origin = journal.get("inbox", received.id, required=True)
                    self.assertIn(source, journal.events[origin.ref]["refs"])

                    async def keep(packet, _activity, wire):
                        row, = [row for row in continuity(wire)["deltas"] if row["id"] == received.id]
                        self.assertEqual((row["ref"], row["content"]), (origin.ref, content))
                        self.assertIn(received.id, packet.manifest["shown"])
                        text = quote(canonical(dict(note=row["content"])))
                        return bash(f"printf %s {text} | continuity keep\nFINAL='Archived the signed reading.'")

                    provider.respond = keep
                    sent = await host.step(tid)
                    self.assertEqual((sent.finish, sent.code, sent.errors), ("local_final", 0, []))
                    kept = threads.get(tid)[1]
                    self.assertEqual(kept.data["note_withdrawals"], {withdrawal_key(SOURCE, segment): 0})
                    self.assertEqual(kept.data["material"]["note"], content)
                    archive(tid)
                    return received, dict(thread=tid, input=origin.ref, note=kept.ref, measurement=source, value=reading)

                async def dispatch(filename, expected, exclude=None):
                    task = threads.open(TOPIC, delta={"open": [QUESTION]})
                    self.clock.advance(5)
                    with self.open() as runtime:
                        pred = forecast(runtime, file(filename, "field", field="direction", equals="west"), horizon=5000)
                        self.assertEqual(item(runtime, pred)["status"], "pending")
                    threads.revise(task, 1, {"evidence": [pred]})
                    selected = {}

                    async def choose(packet, _activity, wire):
                        context = continuity(wire)
                        self.assertFalse(context["deltas"] or packet.manifest["shown"])
                        self.assertEqual(context["focus"]["workset"]["material"]["open"], [QUESTION])
                        parts = [part for part in packet.manifest["included"] if part["kind"] == "image_workspace"]
                        signed_sources = {ref: tid for part in parts for ref, tid in part.get("recall_sources", {}).items()}
                        self.assertNotIn(exclude, signed_sources)
                        seeds = [card["body"]["seed"] for card in context["image_workspace"] if card["kind"] == "recall"]
                        candidates = [seed for seed in seeds if not seed["truncated"] and seed["excerpt"].startswith(TOPIC + ":")]
                        self.assertEqual(len(candidates), 1, seeds)
                        chosen, = candidates
                        self.assertEqual(chosen["ref"], expected["note"])
                        self.assertEqual(signed_sources[chosen["ref"]], expected["thread"])
                        direction = chosen["excerpt"].removesuffix(".").rsplit(" ", 1)[1]
                        value = quote(canonical(dict(direction=direction)))
                        destination = quote(str((area / filename).relative_to(self.native.work)))
                        selected.update(request=packet.envelope["request"], recall=chosen["ref"], direction=direction,
                                        workspace=[part["hash"] for part in parts])
                        return bash(f"printf %s {value} > {destination}\nFINAL='Recorded the reviewed direction.'")

                    provider.respond = choose
                    sent = await host.step(task)
                    self.assertEqual((sent.finish, sent.code, sent.errors), ("local_final", 0, []))
                    job, = sent.jobs
                    action = journal.get("action", job, required=True)
                    self.assertEqual((action.data["request"], action.data["attempts"], action.data["state"]),
                                     (selected["request"], 1, "finished"))
                    shell, = [record for record in self.native.rows("shell-output") if record.get("run_id") == sent.run]
                    self.clock.advance(5)
                    readback, actual = observe(filename, refs=(shell["step_id"],))
                    self.assertEqual(actual, expected["value"])
                    with self.open() as runtime:
                        settlement = result(runtime, pred)
                    self.assertEqual(settlement["evidence"], [readback])
                    self.assertEqual(settlement["status"], "verified" if actual == "west" else "contradicted")
                    state = gate.dynamics.tick()
                    current = next(node for node in state.nodes if node.id == task)
                    self.assertEqual((current.prediction_refs, current.samples), ((pred, settlement["id"]), 1))
                    feedback = journal.get("cursor", gate.dynamics.id, required=True).ref
                    self.assertIn(settlement["id"], journal.events[feedback]["refs"])
                    archive(task)
                    return dict(selected, action=action.ref, actual=actual, shell_output=shell["step_id"], readback=readback,
                                prediction=pred, settlement=settlement["id"], status=settlement["status"], feedback=feedback)

                initial, prior = await note(TOPIC, "initial", measure("meridian.json", "west"))
                other_task = threads.open(OTHER)
                other = replace(initial, segment="other", threads=(other_task,))
                await gate.inbox.receive(other)
                archive(other_task)
                first = await dispatch("first.json", prior)

                target = initial if related else other
                deleted = replace(target, revision=2, phase="deleted", coverage="missing", refs=(),
                                  content="The station withdrew this reading.")
                await gate.inbox.receive(deleted)
                revoked = journal.get("inbox", deleted.id, required=True)
                self.assertEqual(threads.focus(prior["thread"]).get("note_status"), "source_withdrawn" if related else None)
                topic = TOPIC if related else OTHER
                path = "meridian.json" if related else "juniper.json"
                _, updated = await note(topic, "updated", measure(path, "east"))
                second = await dispatch("second.json", updated if related else prior, exclude=prior["note"] if related else None)

            self.assertEqual(len(provider.calls), 4)
            self.assertFalse(gate.ledger.pending())
            self.assertEqual(json.loads((area / "first.json").read_text())["direction"], "west")
            with self.open() as runtime:
                self.assertEqual(result(runtime, first["prediction"])["id"], first["settlement"])
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            evidence.update(prior=prior, withdrawal=revoked.ref, updated=updated, first=first, second=second,
                            provider_calls=len(provider.calls), cold_replay=True)

        config = settings()
        config["scheduling"] = replace(config["scheduling"], image_recall=True, exploration=False, h02_dynamics=True,
                                       workspace_tokens=6400)
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"

        def monotonic():
            return self.clock() / 1000

        self.drive(run, rounds=3, duration=600000, journal=Journal(self.control, clock=self.clock, monotonic=monotonic),
                   clock=dict(now=self.clock, monotonic=monotonic), **config)
        if output := os.environ.get("PISCES_AE_CHAIN_EVIDENCE"):
            with Path(output).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_related_replacement_changes_later_effect(self):
        self.exercise(True)

    def test_unrelated_replacement_preserves_prior_effect(self):
        self.exercise(False)
