"""Native H03 idle recovery under a new authorized synthetic epoch."""

import asyncio

from test_native_sources import AsyncCase, Scheduling, Threads, invoke


class BackgroundEpoch(AsyncCase):
    def exercise(self, *, used_permit):
        from pisces_h01.continuity.journal import Journal

        async def scenario():
            options = {"workspace": True}
            schedule = Scheduling(image_cognition=True)
            async with self.env(scheduling=schedule, options=options) as (j, tid, gate, provider):
                threads = Threads(j)
                sources = tuple(threads.open("Survey source " + str(i),
                                             delta={"note": "Grounded observation."})
                                for i in range(2))
                refs = [threads.get(t)[1].ref for t in sources]
                for t in sources:
                    threads.transition(t, 1, "dormant", "saved source")
                claim = {"cue": "survey", "statement": "Compare follow-up reading.",
                         "assessment": "tentative", "supports": refs, "challenges": []}
                threads.revise(tid, 1, {"impression": claim}, impression_refs=refs)
                threads.transition(tid, 2, "dormant", "available for quiet activity")
                old_work = threads.get(tid)[1].ref
                self.assertEqual(gate.image_cognition.idle(), tid)
                _, marker, _ = gate.image_cognition._idle_state()
                self.assertEqual(marker["activation"]["workset"], old_work)
                old_epoch = j.epoch
                if used_permit:
                    result = await gate.submit(invoke(tid))
                    self.assertTrue(result.usable, result.receipt.reason)
                self.assertEqual(len(provider.calls), int(used_permit))

            reopened = Journal(self.control)
            async with self.env(journal=reopened, scheduling=schedule, options=options) as (
                    j, _unused, gate, provider):
                self.assertGreater(j.epoch, old_epoch)
                label = gate.image_cognition.recover_idle()
                self.assertEqual(label, "discarded" if used_permit else "recovered")
                self.assertIsNone(gate.image_cognition.recover_idle())
                _, stored, state = gate.image_cognition._idle_state()
                self.assertIsNone(stored["active"])
                self.assertEqual([item.thread for item in state.deferred],
                                 [] if used_permit else [tid])
                self.assertEqual(Threads(j).get(tid)[1].ref, old_work)
                self.assertEqual(provider.calls, [])
                self.assertFalse(gate.ledger.pending())

        asyncio.run(asyncio.wait_for(scenario(), timeout=30))

    def test_restart_preserves_grounded_work_when_old_activation_never_spent_a_permit(self):
        self.exercise(used_permit=False)

    def test_restart_does_not_replay_activation_that_already_ran(self):
        self.exercise(used_permit=True)
