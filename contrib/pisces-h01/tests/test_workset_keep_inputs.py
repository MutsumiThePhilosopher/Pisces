"""Exercise observation-bound notes through the native continuity keep worker."""

import asyncio
from shlex import quote
from unittest.mock import patch

from continuity_fixture import AsyncCase
from pisces_h01.codec import canonical
from pisces_h01.continuity.actions import Job
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads
from test_managed_native import bash, until
from test_workspace import continuity


def sample(j, thread, stream, *, revision=1, phase="final", coverage="covered"):
    return Observation("native.note", stream, revision, j.clock(), "Synthetic readback.",
                       "synthetic", phase=phase, coverage=coverage, threads=(thread,))


def keep(note, ids):
    proposal = canonical(dict(note=note, note_inputs=ids))
    return "printf '%s' " + quote(proposal) + " | continuity keep"


class WorksetKeepInputs(AsyncCase):
    def test_live_delivered_ids_bind_note_and_corrected_input_can_replace_it(self):
        async def run(j, subject, gate, provider):
            threads = Threads(j)
            other = threads.open()
            a = sample(j, subject, "first")
            b = sample(j, subject, "second")
            cross = sample(j, other, "outside")
            provisional = sample(j, subject, "unsettled", coverage="provisional")
            await gate.inbox.ingest([a, b, cross, provisional])
            self.assertEqual(j.get("inbox", a.id).ref, j.get("inbox", cross.id).ref)
            edited = None

            async def respond(packet, activity, wire):
                state = continuity(wire)
                delivered = [item["id"] for item in state["deltas"]]
                if edited is None:
                    self.assertEqual(set(delivered), {a.id, b.id, provisional.id})
                    denied = [keep("forged note", ids) for ids in ([cross.id], [provisional.id], [])]
                    script = [f"if {line}; then exit 1; fi" for line in denied]
                    covered = [item["id"] for item in state["deltas"] if item["coverage"] == "covered"]
                    script.extend((keep("West is current.", covered), "FINAL='saved'"))
                    return bash("\n".join(script))
                self.assertIn(edited.id, delivered)
                self.assertNotIn(b.id, delivered)
                self.assertTrue(state["focus"]["note_withheld"])
                self.assertNotIn("West is current.", canonical(state))
                old_only = keep("An earlier input cannot be borrowed.", [b.id])
                return bash(f"if {old_only}; then exit 1; fi\n"
                            + keep("East is current.", [edited.id]) + "\nFINAL='corrected'")

            provider.respond = respond
            async with Host(gate, self.native) as host:
                first = await host.step(subject)
                self.assertEqual((first.finish, first.errors), ("local_final", []), first)
                original = threads.get(subject)[1]
                self.assertEqual(original.data["note_observations"], {a.stream: a.id, b.stream: b.id})
                self.assertIn(j.get("inbox", a.id).ref, parents(j.events[original.ref], j.detail(original.ref)))
                action = next(iter(j.items("action").values()))
                self.assertEqual(action.data["refusals"], ["note_inputs", "note_inputs", "array"])
                edited = sample(j, subject, "first", revision=2, phase="edited")
                await gate.inbox.receive(edited)
                second = await host.step(subject)
                self.assertEqual((second.finish, second.errors), ("local_final", []), second)
                revised = Threads(replay(self.control)).get(subject)[1]
                self.assertEqual(revised.data["note_observations"], {edited.stream: edited.id})
                self.assertEqual(revised.data["material"]["note"], "East is current.")
            self.assertFalse(gate.ledger.pending())
        self.drive(run, calls=2)

    def test_withdrawal_after_worker_staging_refuses_commit(self):
        async def run(j, subject, gate, provider):
            obs = sample(j, subject, "only")
            await gate.inbox.receive(obs)
            original = Threads(j).get(subject)[1].ref

            async def respond(packet, activity, wire):
                row, = continuity(wire)["deltas"]
                return bash(keep("This conclusion will lose its source.", [row["id"]])
                            + "\nsleep 2\nFINAL='staged'")

            provider.respond = respond
            async with Host(gate, self.native) as host:
                pending = asyncio.create_task(host.step(subject))
                try:
                    await until(lambda: any(job.note_inputs for job in host.broker.running.values()))
                    await gate.inbox.receive(sample(j, subject, "only", revision=2, phase="deleted",
                                                    coverage="missing"))
                finally:
                    await pending
            action, = j.items("action").values()
            self.assertEqual((action.data["state"], action.data["reason"]), ("cancelled", "note_inputs"))
            self.assertEqual(Threads(j).get(subject)[1].ref, original)
            self.assertFalse(gate.ledger.pending())
        self.drive(run, calls=1)

    def test_withdrawal_after_action_receipt_fences_workset_write(self):
        async def run(j, subject, gate, provider):
            obs = sample(j, subject, "receipt-bound")
            await gate.inbox.receive(obs)
            original = Threads(j).get(subject)[1].ref
            replaced = []
            audit = Job.audit

            async def respond(packet, activity, wire):
                row, = continuity(wire)["deltas"]
                return bash(keep("The judgment still needs a live source.", [row["id"]])
                            + "\nFINAL='staged'")

            async def before_workset(job, state="running", **details):
                receipt = await audit(job, state, **details)
                if state == "finished" and job.note_inputs:
                    replaced.append(await gate.inbox.receive(sample(
                        j, subject, "receipt-bound", revision=2, phase="deleted", coverage="missing",
                    )))
                return receipt

            provider.respond = respond
            with patch.object(Job, "audit", before_workset):
                async with Host(gate, self.native) as host:
                    step = await host.step(subject)
            self.assertEqual(len(replaced), 1)
            self.assertIn("note_inputs", step.errors)
            action, = j.items("action").values()
            self.assertEqual((action.data["state"], action.data["rc"]), ("finished", 0))
            self.assertEqual(Threads(replay(self.control)).get(subject)[1].ref, original)
            self.assertFalse(gate.ledger.pending())
        self.drive(run, calls=1)
