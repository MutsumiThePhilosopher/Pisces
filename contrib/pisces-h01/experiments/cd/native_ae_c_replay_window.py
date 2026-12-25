"""Exercise the full presented-sample window and a cold owner handoff."""

import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
from shlex import quote
from types import SimpleNamespace

from continuity_fixture import AsyncCase, invoke
from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import events
from pisces_h01.codec import canonical
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.inbox import Observation, RECENT_COVERED_SAMPLES
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


QUESTION = "Which independent gauge reading clarifies the direction?"
SOURCE = "synthetic.window-gauge"


class ReplayWindow(AsyncCase):
    def exercise(self, refresh_oldest):
        folder = self.native.work / self.control.cfg["probe_dir"]
        folder.mkdir()
        (folder / "gauge.json").write_text('{"direction":"west"}\n')
        report = folder / "window-review.json"
        config = dict(calls=12, rounds=3, scheduling=Scheduling(exploration=False), options={"workspace": True})
        evidence = {"refresh_oldest": refresh_oldest, "capacity": RECENT_COVERED_SAMPLES}

        def measure(segment, thread):
            self.clock.advance(1)
            with self.open() as runtime:
                source = runtime.probe("gauge.json", "direction")
            content = canonical(dict(ref=source, reading="west"))
            return Observation(SOURCE, segment, 1, self.clock(), content, "synthetic", coverage="covered",
                               refs=(source,), threads=(thread,))

        async def project(gate, cognition):
            while await gate.inbox.project(cognition.route):
                pass

        async def run():
            async with self.env(**config) as (journal, thread, gate, provider):
                threads = Threads(journal)
                threads.revise(thread, 1, {"goal": "Review independent route measurements", "questions": [QUESTION]})
                samples = [measure(f"sample-{n}", thread) for n in range(RECENT_COVERED_SAMPLES)]
                oldest = samples[0]
                self.assertEqual(len({sample.refs[0] for sample in samples}), RECENT_COVERED_SAMPLES)

                async def present(samples_to_show):
                    for sample in samples_to_show:
                        await gate.inbox.receive(sample)
                    sent = await gate.submit(invoke(thread))
                    self.assertTrue(sent.usable)
                    expected = [sample.id for sample in samples_to_show]
                    self.assertEqual(provider.calls[-1][0].manifest["shown"], expected)

                for offset in range(0, len(samples), 8):
                    await present(samples[offset:offset + 8])
                cursor_id = "shown." + thread
                initial = journal.get("cursor", cursor_id, required=True)
                fingerprints = initial.data["covered_samples"]["fingerprints"]
                self.assertEqual(len(fingerprints), RECENT_COVERED_SAMPLES)
                old_record = journal.get("inbox", oldest.id, required=True)
                old_fingerprint = gate.inbox.sample_fingerprint(old_record)
                self.assertEqual(fingerprints[0], old_fingerprint)
                source = oldest if refresh_oldest else samples[-1]
                await present([replace(source, segment="re-presented", occurred=self.clock())])
                await present([measure("overflow", thread)])
                after = journal.get("cursor", cursor_id, required=True)
                retained = after.data["covered_samples"]["fingerprints"]
                self.assertEqual(len(retained), RECENT_COVERED_SAMPLES)
                evidence.update(first_epoch=journal.epoch, retained=old_fingerprint in retained,
                                cursor=after.ref, first_model_calls=len(provider.calls))
                refs = [record.ref for _, record in gate.inbox.rows()]
                self.assertEqual(len(refs), RECENT_COVERED_SAMPLES + 2)
                await project(gate, Cognition(SimpleNamespace(g=gate, authorize=None, wake=asyncio.Event())))
                current = threads.get(thread)[0]
                threads.transition(thread, current.version, "dormant", "repeated_material")

            async with self.env(journal=Journal(self.control), **config) as (journal, base, gate, provider):
                self.assertGreater(journal.epoch, evidence["first_epoch"])
                threads = Threads(journal)
                threads.transition(base, 1, "archived", "Unrelated setup")
                self.assertEqual(journal.get("cursor", cursor_id, required=True).ref, evidence["cursor"])
                relay = replace(oldest, segment="late-relay", occurred=self.clock())
                await gate.inbox.receive(relay)

                async with Host(gate, self.native) as host:
                    cognition = Cognition(host)
                    await project(gate, cognition)
                    relayed = journal.get("inbox", relay.id, required=True)
                    current = threads.get(thread)[0]
                    state_after_relay = current.data["state"]
                    self.assertEqual(state_after_relay, "dormant" if evidence["retained"] else "runnable")
                    self.assertEqual([ident for ident, _ in gate.inbox.relevant(thread)], [relay.id])
                    self.assertFalse(provider.calls)
                    self.assertFalse(report.exists())
                    new = measure("new-same-value", thread)
                    self.assertNotEqual(new.refs, oldest.refs)
                    await gate.inbox.receive(new)
                    await project(gate, cognition)
                    fresh = journal.get("inbox", new.id, required=True)
                    self.assertEqual(journal.get("cursor", "routing", required=True).data["through"], fresh.data["ordinal"])
                    current = threads.get(thread)[0]
                    self.assertEqual(current.data["state"], "runnable")
                    self.assertIn(fresh.ref if evidence["retained"] else relayed.ref, journal.events[current.ref]["refs"])

                    async def review(packet, _activity, wire):
                        entries = [row for row in continuity(wire)["deltas"] if row["source"] == SOURCE]
                        self.assertEqual([row["id"] for row in entries], [relay.id, new.id])
                        self.assertEqual(packet.manifest["shown"], [relay.id, new.id])
                        data = quote(entries[-1]["content"])
                        path = quote(str(report.relative_to(self.native.work)))
                        return bash(f"printf %s {data} > {path}\nFINAL='Reviewed the new signed reading.'")

                    provider.respond = review
                    outcome = await host.step(thread)
                    self.assertEqual((outcome.finish, outcome.code, outcome.errors), ("local_final", 0, []))
                    self.assertEqual(len(provider.calls), 1)
                    self.assertFalse(gate.ledger.pending())
                    job, = outcome.jobs
                    action = journal.get("action", job, required=True)
                    self.assertEqual((action.data["state"], action.data["attempts"]), ("finished", 1))
                    stdout, = [row for row in self.native.rows("shell-output") if row.get("run_id") == outcome.run]
                    with self.open() as runtime:
                        verified = runtime.probe(report.name, "ref", refs=(stdout["step_id"],))
                        reading = events.verify(self.control, runtime.store.adapter.original(runtime.db, verified))
                    self.assertEqual(reading["payload"]["detail"]["value"], new.refs[0])
                    self.assertEqual(threads.get(thread)[1].data["material"]["questions"], [QUESTION])
                    self.assertEqual(replay(self.control).checksum(), journal.checksum())
                    evidence.update(second_epoch=journal.epoch, state_after_relay=state_after_relay,
                                    relay=relayed.ref, fresh=fresh.ref, action=action.ref, independent_read=verified,
                                    second_model_calls=len(provider.calls), cold_replay=True)

        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        asyncio.run(asyncio.wait_for(run(), 100))
        if path := os.environ.get("PISCES_AE_C_WINDOW_EVIDENCE"):
            with Path(path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")
        self.assertEqual(evidence["retained"], refresh_oldest)

    def test_recently_represented_receipt_stays_dormant(self):
        self.exercise(True)

    def test_evicted_receipt_can_wake(self):
        self.exercise(False)
