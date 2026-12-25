"""A later equal-valued note does not certify a claim's withdrawn old source."""

from dataclasses import replace
import json
import os
from pathlib import Path
from shlex import quote

from continuity_fixture import AsyncCase
from test_common_intention import opts
from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import events
from pisces_h01.codec import canonical
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads


TOPIC = "Cedar station gauge"
TEXT = f"{TOPIC}: signed reading west."
QUESTION = "Which route is supported by the current measurement?"


class SameTextRecertification(AsyncCase):
    settings = {"context_token_budget": 6400}

    def exercise(self, revoked):
        folder = self.native.work / self.control.cfg["probe_dir"]
        folder.mkdir()
        record = {"revoked": revoked}

        def readback(name, refs=()):
            with self.open() as runtime:
                ref = runtime.probe(name, "direction", refs=refs)
                receipt = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
            self.assertEqual((receipt["producer"], receipt["payload"]["covered"]), ("observer", True))
            if refs:
                self.assertEqual(receipt["causal_refs"], list(refs))
            return dict(ref=ref, **receipt["payload"]["detail"])

        def measure(name):
            (folder / name).write_text(canonical(dict(direction="west")))
            self.clock.advance(1)
            return readback(name)["ref"]

        def keep(fields):
            text = quote(canonical(fields))
            return bash(f"printf %s {text} | continuity keep\nFINAL='Kept the signed reference.'")

        async def run(journal, source, gate, provider):
            threads = Threads(journal)
            threads.revise(source, 1, {"topic": TOPIC})
            original = Observation("synthetic.cedar", "first", 1, journal.clock(), TEXT, "synthetic",
                                   coverage="covered", threads=(source,), refs=(measure("first-gauge.json"),))

            async with Host(gate, self.native) as host:
                async def launch(thread, respond):
                    failure = []

                    async def checked(*args):
                        try:
                            return await respond(*args)
                        except Exception as error:
                            failure.append(error)
                            raise

                    provider.respond = checked
                    result = await host.step(thread)
                    if failure:
                        raise failure[0]
                    self.assertEqual((result.finish, result.code, result.errors), ("local_final", 0, []))
                    return result

                async def save_note(message):
                    await gate.inbox.receive(message)

                    async def receive(packet, _activity, wire):
                        body, = [row for row in continuity(wire)["deltas"] if row["id"] == message.id]
                        self.assertIn(message.id, packet.manifest["shown"])
                        return keep({"note": body["content"]})

                    await launch(source, receive)
                    saved = threads.get(source)[1]
                    self.assertEqual(saved.data["material"]["note"], TEXT)
                    self.assertTrue(saved.data["note_withdrawals"])
                    return saved

                prior = await save_note(original)
                recipient = threads.open(TOPIC, delta={"open": [QUESTION]})
                claim = dict(cue=TOPIC, statement="The current route is west.", assessment="tentative",
                             supports=[prior.ref], challenges=[])

                async def save_claim(value, expected):
                    async def cite(packet, _activity, wire):
                        self.assertFalse(packet.manifest["shown"])
                        manifest, = [part for part in packet.manifest["included"] if part["kind"] == "image_workspace"]
                        self.assertEqual(manifest["recall_sources"][expected.ref], source)
                        cards = [card["body"]["seed"] for card in continuity(wire)["image_workspace"] if card["kind"] == "recall"]
                        selected, = [card for card in cards if card["ref"] == expected.ref]
                        self.assertEqual((selected["excerpt"], selected["truncated"]), (TEXT, False))
                        return keep({"impression": value})

                    await launch(recipient, cite)
                    saved = threads.get(recipient)[1]
                    self.assertEqual(saved.data["material"]["impression"], value)
                    return saved

                first_claim = await save_claim(claim, prior)
                self.assertIn("impression", threads.focus(recipient)["workset"]["material"])
                withdrawal = None
                if revoked:
                    change = replace(original, revision=2, phase="deleted", content="Earlier measurement withdrawn.",
                                     refs=(), coverage="missing")
                    await gate.inbox.receive(change)
                    withdrawal = journal.get("inbox", change.id, required=True).ref
                    self.assertEqual(threads.focus(recipient)["impression_status"]["status"], "superseded")
                    update = replace(original, segment="replacement", occurred=journal.clock(),
                                     refs=(measure("second-gauge.json"),))
                else:
                    update = replace(original, revision=2, phase="edited", occurred=journal.clock())
                latest = await save_note(update)
                self.assertNotEqual(latest.ref, prior.ref)
                self.assertEqual(latest.data["material"]["note"], prior.data["material"]["note"])
                self.assertEqual(prior.data["note_withdrawals"] == latest.data["note_withdrawals"], not revoked)
                self.assertEqual(threads.get(recipient)[1].ref, first_claim.ref)

                async def assess(filename):
                    presented = {}

                    async def decision(packet, _activity, wire):
                        focus = continuity(wire)["focus"]
                        work = focus["workset"]["material"]
                        self.assertEqual(work["open"], [QUESTION])
                        supported = work.get("impression")
                        status = focus.get("impression_status", {}).get("status")
                        presented.update(status=status, supports=supported["supports"] if supported else [],
                                         request=packet.envelope["request"])
                        body = quote(canonical(dict(direction="west" if supported else "hold")))
                        target = quote(str((folder / filename).relative_to(self.native.work)))
                        return bash(f"printf %s {body} > {target}\nFINAL='Recorded the current determination.'")

                    sent = await launch(recipient, decision)
                    job, = sent.jobs
                    action = journal.get("action", job, required=True)
                    self.assertEqual((action.data["state"], action.data["attempts"], action.data["request"]),
                                     ("finished", 1, presented["request"]))
                    output, = [row for row in self.native.rows("shell-output") if row.get("run_id") == sent.run]
                    proof = readback(filename, refs=(output["step_id"],))
                    return dict(presented, action=action.ref, readback=proof, shell_output=output["step_id"])

                before = await assess("before-ack.json")
                acknowledged = dict(claim, supports=[prior.ref, latest.ref])
                updated = await save_claim(acknowledged, latest)
                after = await assess("after-ack.json")
                self.assertEqual((after["readback"]["value"], after["supports"]), ("west", [prior.ref, latest.ref]))
                self.assertIn(first_claim.ref, journal.events)
                self.assertEqual(len(provider.calls), 6)
                self.assertFalse(gate.ledger.pending())
                self.assertEqual(replay(self.control).checksum(), journal.checksum())
                record.update(previous_note=prior.ref, current_note=latest.ref, old_claim=first_claim.ref,
                              updated_claim=updated.ref, withdrawal=withdrawal, old_measurement=original.refs[0],
                              current_measurement=update.refs[0], before=before, after=after, cold_replay=True)

        config = opts()
        config["options"]["common_attention"] = False
        config["scheduling"] = replace(config["scheduling"], image_recall=True, exploration=False,
                                       broadcast=False, workspace_tokens=6400)
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        self.drive(run, rounds=3, **config)
        if output := os.environ.get("PISCES_AE_D_RECERTIFICATION"):
            with Path(output).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
        expected = ("hold", "superseded", []) if revoked else ("west", None, [record["previous_note"]])
        self.assertEqual((record["before"]["readback"]["value"], record["before"]["status"], record["before"]["supports"]), expected)

    def test_withdrawn_source_requires_explicit_new_citation(self):
        self.exercise(True)

    def test_metadata_preserves_existing_claim(self):
        self.exercise(False)
