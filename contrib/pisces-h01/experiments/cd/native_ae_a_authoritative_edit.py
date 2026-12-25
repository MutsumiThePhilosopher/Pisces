"""An explicit source correction fences both a held draft and cold note reuse."""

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


TOPIC = "Harbor gauge review"
QUESTION = "Which independently observed direction is current?"


class AuthoritativeEdit(AsyncCase):
    def exercise(self, mode):
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        evidence = {"mode": mode}
        expected_retired = mode == "related"

        def readback(name, refs=()):
            with self.open() as runtime:
                ref = runtime.probe(name, "direction", refs=refs)
                record = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
            self.assertEqual((record["producer"], record["payload"]["matcher"], record["payload"]["covered"]),
                             ("observer", "file/v1", True))
            if refs:
                self.assertEqual(record["causal_refs"], list(refs))
            return dict(ref=ref, **record["payload"]["detail"])

        def measure(name, value):
            (area / name).write_text(canonical(dict(direction=value)))
            self.clock.advance(1)
            return readback(name)

        def keep(note):
            body = quote(canonical(dict(note=note)))
            return bash(f"printf %s {body} | continuity keep\nFINAL='Kept the signed reading.'")

        def effect(name, value):
            path = quote(str((area / name).relative_to(self.native.work)))
            body = quote(canonical(dict(direction=value)))
            return bash(f"printf %s {body} > {path}\nFINAL='Recorded the review.'")

        def configuration():
            config = opts()
            config["scheduling"] = replace(config["scheduling"], image_recall=True, exploration=False)
            return config

        west = measure("original-gauge.json", "west")
        east = measure("updated-gauge.json", "east")
        note = f"{TOPIC}: verified direction west."
        replacement = f"{TOPIC}: verified direction east."

        async def run():
            async with self.env(**configuration()) as (journal, source_task, gate, provider), Host(gate, self.native) as host:
                threads = Threads(journal)
                threads.revise(source_task, 1, {"topic": TOPIC})
                other_task = threads.open("Different harbor")
                original = Observation("synthetic.harbor", "original", 1, journal.clock(), note, "synthetic",
                                       threads=(source_task,), refs=(west["ref"],))
                other = replace(original, segment="other", threads=(other_task,))
                await gate.inbox.receive(original)
                await gate.inbox.receive(other)
                threads.transition(other_task, 1, "archived", "Other source")
                pin = withdrawal_key(original.source, original.segment)

                async def from_input(packet, _activity, wire):
                    source, = [row for row in continuity(wire)["deltas"] if row["id"] == original.id]
                    self.assertIn(original.id, packet.manifest["shown"])
                    return keep(source["content"])

                provider.respond = from_input
                self.assertEqual((await host.step(source_task)).finish, "local_final")
                prior = threads.get(source_task)[1]
                self.assertEqual(prior.data["note_withdrawals"], {pin: 0})
                threads.transition(source_task, threads.get(source_task)[0].version, "archived", "Saved first source")
                recipient = threads.open(TOPIC, delta={"open": [QUESTION]})

                async def from_recall(packet, _activity, wire):
                    self.assertFalse(packet.manifest["shown"])
                    recalled, = [card["body"]["seed"] for card in continuity(wire)["image_workspace"]
                                 if card["kind"] == "recall" and card["body"]["seed"]["ref"] == prior.ref]
                    self.assertFalse(recalled["truncated"])
                    self.assertEqual(packet.envelope["readset"][pin], 0)
                    return keep(recalled["excerpt"])

                provider.respond = from_recall
                self.assertEqual((await host.step(recipient)).finish, "local_final")
                derived = threads.get(recipient)[1]
                self.assertEqual(derived.data["note_withdrawals"], {pin: 0})

                scope = other if mode == "unrelated" else original
                resource = withdrawal_key(scope.source, scope.segment)
                content, refs, effects = (note, (west["ref"],), ()) if mode == "metadata" else (replacement, (east["ref"],), (resource,))
                edit = replace(scope, phase="edited", revision=2, content=content, refs=refs, effects=effects)
                presented, release = asyncio.Event(), asyncio.Event()
                captured = {}

                async def draft(packet, _activity, wire):
                    current = continuity(wire)["focus"]["workset"]["material"]
                    self.assertEqual(current["note"], note)
                    self.assertEqual(packet.envelope["readset"][pin], 0)
                    captured.update(packet.envelope)
                    presented.set()
                    await release.wait()
                    return effect("inflight.json", "west")

                provider.respond = draft
                pending = asyncio.create_task(host.step(recipient))
                try:
                    await asyncio.wait_for(presented.wait(), 18)
                    self.assertTrue(gate.valid(captured, allow_pending=True))
                    async with gate.inbox.lock:
                        writing = asyncio.create_task(gate.inbox.receive(edit))
                        await asyncio.sleep(0)
                        queued_valid = gate.valid(captured, allow_pending=True)
                    await writing
                    committed_valid = gate.valid(captured, allow_pending=True)
                    self.assertEqual((queued_valid, committed_valid), (not expected_retired, not expected_retired))
                finally:
                    release.set()
                sent = await pending
                edit_row = journal.get("inbox", edit.id, required=True)
                self.assertEqual(journal.get("stream", edit.stream, required=True).data["id"], edit.id)
                self.assertEqual(len(sent.jobs), 0 if expected_retired else 1)
                action_ref = None
                origin = sent.run
                if sent.jobs:
                    job, = sent.jobs
                    action = journal.get("action", job, required=True)
                    self.assertEqual((action.data["request"], action.data["state"], action.data["attempts"]),
                                     (captured["request"], "finished", 1))
                    stdout, = [row for row in self.native.rows("shell-output") if row.get("run_id") == sent.run]
                    origin = stdout["step_id"]
                    action_ref = action.ref
                old = readback("inflight.json", refs=(origin,))
                self.assertEqual((old["exists"], old.get("value")), (not expected_retired, None if expected_retired else "west"))
                evidence.update(queued_valid=queued_valid, committed_valid=committed_valid, edit=edit_row.ref,
                                effect_binding=bool(effects), pin=pin, prior=prior.ref, derived=derived.ref,
                                inflight=old, inflight_action=action_ref, inflight_request=captured["request"],
                                inflight_readback_origin=origin, first_epoch=journal.epoch)

            meter = self.control.directory / budget.FILENAME
            self.assertTrue(budget.snapshot(self.control.directory)["paused"])
            meter.rename(meter.with_name("edit-first-owner.sqlite"))
            restarted = Native(self.home, resume=True)
            self.addCleanup(restarted.stop)
            async with self.env(journal=Journal(self.control), **configuration()) as (journal, _, gate, provider), Host(gate, restarted) as host:
                threads = Threads(journal)
                self.assertGreater(journal.epoch, evidence["first_epoch"])
                self.assertEqual(threads.get(source_task)[1].ref, evidence["prior"])
                self.assertEqual(threads.get(recipient)[1].ref, evidence["derived"])
                self.assertEqual(threads.get(recipient)[1].data["material"]["note"], note)
                cold = {}

                async def review(_packet, _activity, wire):
                    focus = continuity(wire)["focus"]
                    material = focus["workset"]["material"]
                    self.assertEqual(material["open"], [QUESTION])
                    cold.update(note_status=focus.get("note_status"), note=material.get("note"))
                    return effect("cold-review.json", "west" if material.get("note") == note else "hold")

                provider.respond = review
                final = await host.step(recipient)
                self.assertEqual((final.finish, final.code, final.errors), ("local_final", 0, []))
                job, = final.jobs
                action = journal.get("action", job, required=True)
                self.assertEqual((action.data["state"], action.data["attempts"]), ("finished", 1))
                output, = [row for row in restarted.rows("shell-output") if row.get("run_id") == final.run]
                check = readback("cold-review.json", refs=(output["step_id"],))
                self.assertEqual(check["value"], "hold" if expected_retired else "west")
                expected_status = "source_withdrawn" if expected_retired else None
                self.assertEqual(cold, dict(note_status=expected_status, note=None if expected_retired else note))
                self.assertEqual(threads.focus(source_task).get("note_status"), expected_status)
                self.assertEqual(replay(self.control).checksum(), journal.checksum())
                evidence.update(cold_review=check, cold_focus=cold, cold_action=action.ref,
                                cold_readback_origin=output["step_id"], cold_replay=True, second_epoch=journal.epoch)

        asyncio.run(asyncio.wait_for(run(), 110))
        if output := os.environ.get("PISCES_AE_A_EDIT_EVIDENCE"):
            with Path(output).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_related_authoritative_edit(self):
        self.exercise("related")

    def test_unrelated_authoritative_edit(self):
        self.exercise("unrelated")

    def test_same_content_metadata_edit(self):
        self.exercise("metadata")
