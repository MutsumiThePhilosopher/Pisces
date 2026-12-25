"""Source liveness of notes explicitly bound to current inbox observations."""

import asyncio
from dataclasses import replace

from continuity_fixture import AsyncCase, invoke
from deep_fixture import HTTP, chat, profile
from pisces_h01.codec import Rejected, canonical
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.policy import window
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads, image_recall_current
from test_workspace import continuity


NOTE = "The test grove currently follows the western rule."


async def sample(j, gate, thread, source, *, revision=1, phase="final"):
    observation = Observation(source, "segment", revision, j.clock(), "Synthetic observation.",
                              "synthetic", phase=phase, coverage="missing" if phase=="deleted" else "covered",
                              threads=(thread,))
    ident = await gate.inbox.receive(observation)
    return j.get("inbox", ident, required=True).ref


class WorksetNoteObservations(AsyncCase):
    def test_scoped_binding_survives_replay_and_withholds_only_bound_material(self):
        async def run(j, _, gate, provider):
            threads = Threads(j)
            subject = threads.open(delta={"page": "A saved plan."})
            untied = threads.open(delta={"note": NOTE})
            related = await sample(j, gate, subject, "report.related")
            unrelated = await sample(j, gate, untied, "report.unrelated")
            with self.assertRaisesRegex(Rejected, "note_observations"):
                threads.revise(subject, 1, {"note": NOTE}, note_observations=(unrelated,))
            ref = threads.revise(subject, 1, {"note": NOTE}, note_observations=(related,))
            self.assertIn(related, j.events[ref]["refs"])
            await sample(j, gate, untied, "report.unrelated", revision=2, phase="deleted")
            first = await gate.submit(invoke(subject))
            self.assertTrue(first.usable)
            self.assertIn(NOTE, canonical(provider.calls[-1][1]))
            await sample(j, gate, subject, "report.related", revision=2, phase="deleted")
            self.assertFalse(image_recall_current(j, ref, subject, {"synthetic"}))
            ref = threads.revise(subject, 2, {"topic": "Only a topic update"})
            frozen = replay(self.control)
            self.assertEqual(Threads(frozen).get(subject)[1].data["material"]["note"], NOTE)
            self.assertEqual(Threads(frozen).get(subject)[1].ref, ref)
            self.assertEqual(Threads(frozen).portable(untied)["workset"]["material"]["note"], NOTE)
            second = await gate.submit(invoke(subject))
            self.assertTrue(second.usable)
            focus = continuity(provider.calls[-1][1])["focus"]
            self.assertTrue(focus["note_withheld"])
            self.assertEqual(focus["workset"]["material"]["page"], "A saved plan.")
            self.assertNotIn(NOTE, canonical(focus))
            with self.assertRaisesRegex(Rejected, "note_observations"):
                threads.revise(subject, 3, {"note": NOTE}, note_observations=(related,))
            threads.revise(subject, 3, {"note": "Rule unresolved."}, note_observations=())
            self.assertEqual(threads.portable(subject)["workset"]["material"]["note"], "Rule unresolved.")
        self.drive(run, calls=2)

    def test_related_loss_invalidates_a_presented_request(self):
        async def respond(packet, activity, wire):
            self.assertIn(NOTE, canonical(wire))
            gate = activity.gate
            subject = packet.envelope["thread"]
            async with gate.inbox.lock:
                update = asyncio.create_task(sample(gate.j, gate, subject, "report.related",
                                                    revision=2, phase="deleted"))
                await asyncio.sleep(0)
                self.assertFalse(gate.valid(packet.envelope, allow_pending=True))
            await update
            return "The earlier source was presented."

        async def run(j, _, gate, provider):
            threads = Threads(j)
            subject = threads.open()
            related = await sample(j, gate, subject, "report.related")
            threads.revise(subject, 1, {"note": NOTE}, note_observations=(related,))
            result = await gate.submit(invoke(subject))
            self.assertFalse(result.usable)
            self.assertTrue(provider.calls)
            self.assertFalse(j.items("action") or gate.ledger.pending())
        self.drive(run, respond=respond, calls=1)

    def test_ordinary_edit_retires_warm_prompt_that_held_bound_note(self):
        flash = window(profile(mode="tools", calls=2, buffer_seconds=450))

        async def run(j, _, gate, provider):
            threads = Threads(j)
            subject = threads.open()
            related = await sample(j, gate, subject, "report.related")
            threads.revise(subject, 1, {"note": NOTE}, note_observations=(related,))
            http = HTTP([chat("Initial report."), chat("Revised readout.")])
            gate.providers["deepseek"] = DeepSeek(flash, http)
            iv = invoke(subject)
            self.assertTrue((await gate.submit(iv)).usable)
            self.assertIn(NOTE, canonical(http.calls[0]))
            await sample(j, gate, subject, "report.related", revision=2, phase="edited")
            followup = replace(iv, native=dict(iv.native, messages=[*iv.native["messages"],
                                {"role": "user", "content": "Recheck the rule."}]))
            result = await gate.submit(followup)
            self.assertTrue(result.usable)
            self.assertNotIn(NOTE, canonical(http.calls[1]))
            self.assertEqual(result.receipt.wire()["protocol"]["rollover"], "recall_source_revised")
            self.assertFalse(j.items("action") or gate.ledger.pending())
        self.drive(run, profile=flash, calls=2, receive=10000, scheduling=Scheduling().window())
