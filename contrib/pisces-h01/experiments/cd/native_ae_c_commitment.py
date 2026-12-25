"""Matched background preemption, committed local work, and resumption."""
import asyncio
import json
import os
from pathlib import Path
from shlex import quote

from continuity_fixture import AsyncCase
from test_background_recovery import setup
from test_managed_native import bash
from test_prediction import file, forecast, result
from test_workspace import continuity

from pisces_h01.codec import canonical
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import Journal, replay, uuid4
from pisces_h01.continuity.ledger import bound_receipt
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


QUESTION = "Does the earlier tide change the expected route?"
CONTINUATION = "Compare the two original observations after the commitment."
NOTICE = "Prior commitment is now ready: record the independently checkable delivery."


class CommitmentResume(AsyncCase):
    def exercise(self, incremental, linked):
        directory = self.control.cfg["probe_dir"]
        folder = self.native.work / directory
        folder.mkdir()
        output = folder / "commitment.json"
        old_effect = self.native.work / "prior-pass.txt"
        with self.open() as runtime:
            expected = forecast(runtime, file(output.name, "field", field="state", equals="delivered"), horizon=8000)
        evidence = {"incremental": incremental, "linked": linked}

        async def run(journal, initial, gate, provider):
            threads = Threads(journal)
            threads.transition(initial, 1, "archived", "Unused fixture thread")
            earlier, later = "40000000-0000-4000-8000-000000000010", "40000000-0000-4000-8000-000000000020"
            background = threads.open("Background inquiry", tid=later if incremental else earlier)
            setup(journal, background)
            revision, work = threads.get(background)
            threads.revise(background, revision.version, dict(questions=[QUESTION], continuations=[CONTINUATION]))
            commitment = threads.open("Existing commitment", delta={"goal": "Complete the queued delivery",
                                                                   "next_action": "Record actual delivery"},
                                      tid=earlier if incremental else later)
            threads.transition(commitment, 1, "dormant", "Wait for a delivery window")
            self.assertEqual(threads.get(background)[0].data["state"], "dormant")
            held, release = asyncio.Event(), asyncio.Event()
            calls = []

            async def provider_reply(packet, _activity, wire):
                thread = packet.envelope["thread"]
                context = continuity(wire)
                calls.append((thread, packet.envelope["request"], packet.manifest.get("background_plan")))
                data = context["focus"]["workset"]["material"]
                if thread == commitment:
                    self.assertEqual(len(calls), 2)
                    self.assertEqual(context["focus"]["next_action"], "Record actual delivery")
                    self.assertIn(NOTICE, str(wire))
                    contents = quote(canonical({"state": "delivered"}))
                    path = quote(f"{directory}/commitment.json")
                    keep = quote(canonical({"status": "dormant", "reason": "Delivery recorded; awaiting independent check"}))
                    return bash(f"printf %s {contents} > {path}\nprintf %s {keep} | continuity keep\nFINAL='Delivered'")
                self.assertEqual(thread, background)
                self.assertEqual(data["questions"], [QUESTION])
                self.assertEqual(data["continuations"], [CONTINUATION])
                if len(calls) == 1:
                    self.assertTrue(calls[-1][-1])
                    held.set()
                    await asyncio.wait_for(release.wait(), 25)
                    if provider.interrupts:
                        return bound_receipt(packet, "cancelled", activity=uuid4(), usage=None)
                    return bash("printf %s original > prior-pass.txt\nFINAL='Kept the original question'")
                self.assertEqual(len(calls), 3)
                self.assertTrue(output.is_file())
                return bash("FINAL='Continue from the saved question'")

            provider.respond = provider_reply
            async with Host(gate, self.native) as host:
                cognition = Cognition(host)
                host.authorize = cognition.authorize
                await cognition.opportunity()
                self.assertIsNotNone(cognition.foreground)
                try:
                    await asyncio.wait_for(held.wait(), 17)
                    _, idle, _ = gate.image_cognition._idle_state()
                    roots = idle["active"]["refs"]
                    recipients = (commitment, background) if linked else (commitment,)

                    async def receive(revision, phase, coverage):
                        self.clock.advance(10)
                        notice = Observation("synthetic.commitment", "delivery.ready", revision, self.clock(),
                                             NOTICE, "synthetic", phase=phase, coverage=coverage, threads=recipients)
                        await gate.inbox.receive(notice)
                        while await gate.inbox.project(cognition.route):
                            pass
                        return notice

                    if incremental:
                        transient = await receive(1, "partial", "provisional")
                        self.assertFalse(provider.interrupts)
                        self.assertEqual(threads.get(commitment)[0].data["state"], "dormant")
                        evidence["provisional_ref"] = journal.get("inbox", transient.id).ref
                    notice = await receive(2 if incremental else 1, "final", "covered")
                    self.assertEqual(len(provider.interrupts), int(linked))
                    self.assertFalse(cognition.foreground.done())
                    self.assertEqual(threads.get(commitment)[0].data["reason"], "linked_input")
                    self.assertFalse(output.exists() or old_effect.exists())
                finally:
                    release.set()
                first = await cognition.foreground
                await cognition.finish()
                deferred = gate.image_cognition._idle_state()[2].deferred
                self.assertEqual([d.thread for d in deferred], [background] if linked else [])
                if linked:
                    self.assertEqual(list(deferred[0].refs), roots)
                    self.assertFalse(first.jobs or old_effect.exists())
                    self.assertEqual(first.finish, "yield")
                else:
                    self.assertEqual(old_effect.read_text(), "original")
                    self.assertEqual(first.finish, "local_final")

                async def serve(expected_thread):
                    self.clock.advance(10)
                    cognition.until_rest = gate.controls.monotonic()
                    await cognition.opportunity()
                    self.assertIsNotNone(cognition.foreground)
                    lease = journal.get("runtime", gate.grant.id, required=True)
                    schedule = journal.detail(lease.ref)["facts"]["decision"]
                    served = await cognition.foreground
                    await cognition.finish()
                    self.assertEqual(served.thread, expected_thread, schedule)
                    return served

                urgent = await serve(commitment)
                self.assertEqual((urgent.thread, urgent.code, urgent.finish), (commitment, 0, "local_final"))
                job, = urgent.jobs
                action = journal.get("action", job, required=True)
                self.assertEqual((action.data["state"], action.data["attempts"]), ("finished", 1))
                shell, = [row for row in self.native.rows("shell-output") if row.get("run_id") == urgent.run]
                self.clock.advance(10)
                with self.open() as runtime:
                    observed = runtime.probe(output.name, "state", refs=(shell["step_id"],))
                    settled = result(runtime, expected)
                    self.assertEqual((settled["status"], settled["evidence"]), ("verified", [observed]))
                resumed = await serve(background)
                self.assertEqual((resumed.thread, resumed.code, resumed.finish), (background, 0, "local_final"))
                self.assertFalse(gate.image_cognition._idle_state()[2].deferred)
                self.assertEqual([thread for thread, _, _ in calls], [background, commitment, background])
                self.assertIn(notice.id, provider.calls[1][0].manifest["shown"])
                if incremental:
                    self.assertNotIn(transient.id, provider.calls[1][0].manifest["shown"])
                self.assertEqual(threads.get(background)[1].data["material"]["questions"], [QUESTION])
                self.assertFalse(gate.ledger.pending())
                self.assertEqual(replay(self.control).checksum(), journal.checksum())
                evidence.update(notice=journal.get("inbox", notice.id).ref, model_calls=len(calls),
                                interrupted=len(provider.interrupts), deferred=bool(deferred),
                                prior_published=old_effect.exists(), commitment_action=action.ref,
                                commitment_measurement=observed, settlement=settled["id"],
                                question_retained=True, cold_replay=True)

        config = Scheduling(lease=1, image_cognition=True, image_recall=False)
        self.drive(run, calls=6, rounds=4, duration=600000, scheduling=config, options={"workspace": True},
                   journal=Journal(self.control, clock=self.clock, monotonic=lambda: self.clock()/1000),
                   clock={"now": self.clock, "monotonic": lambda: self.clock()/1000})
        if path := os.environ.get("PISCES_AE_C_COMMITMENT_EVIDENCE"):
            with Path(path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_final_linked(self):
        self.exercise(False, True)

    def test_final_control(self):
        self.exercise(False, False)

    def test_incremental_linked(self):
        self.exercise(True, True)

    def test_incremental_control(self):
        self.exercise(True, False)
