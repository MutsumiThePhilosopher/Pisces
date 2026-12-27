"""Check that a late fixed NI-5 result cannot cross a native owner handoff."""
import asyncio
from dataclasses import replace
import os

from continuity_fixture import AsyncCase
from test_multi_reflections import settings

from experiments.three_line_integration import native_sustained_advisory
from experiments.three_line_integration.test_ni5_shadow import SyntheticFixture
from pisces_h01 import predict
from pisces_h01.codec import millis
from pisces_h01.continuity.journal import Journal, parents, replay
from pisces_h01.continuity.ni5_shadow import Audit

from .replay import write


class NI5OwnerHandoff(SyntheticFixture, AsyncCase):
    settings = {"identity_scope": "informed_test"}

    def test_same_owner(self):
        self.run_arm("same_owner")

    def test_restart_without_new_shadow(self):
        self.run_arm("restart_without_new_shadow")

    def test_restart_with_new_shadow(self):
        self.run_arm("restart_with_new_shadow")

    def run_arm(self, arm):
        asyncio.run(asyncio.wait_for(self.exercise(arm), timeout=60))

    async def exercise(self, arm):
        self.assertTrue(os.environ.get("PISCES_NI5_FIXED_EXAMPLES"))
        self.clock.t = millis()
        trial, _, expected = native_sustained_advisory.SustainedAdvisory.trial(self)
        journal = Journal(self.control, clock=self.clock, monotonic=lambda: self.clock() / 1000)
        options = settings()
        options["scheduling"] = replace(options["scheduling"], h02_dynamics=True, self_model=True)
        options.update(journal=journal, clock={"now": self.clock})
        new = None

        async def completed(gate):
            await asyncio.to_thread(gate.dynamics.tick, "idle")
            board = gate.compiler.workspace
            await board.update()
            await board.drain()
            refs = [journal.get("cursor", key, required=True).ref for key in (gate.dynamics.id, "board")]
            wake = asyncio.Event()
            audit = Audit(gate, trial)
            audit.start(refs, wake)
            await asyncio.wait_for(wake.wait(), 15)
            returned, facts = audit.task.result()
            self.assertEqual(list(returned), refs)
            self.assertEqual(facts["status"], "scored", facts)
            self.assertEqual(facts["probability"], expected)
            call = dict(owner=[journal.epoch, journal.grant], refs=refs, trial=facts["trial"],
                        probability=facts["probability"], authority=facts["authority"],
                        expires_at=facts["expires_at"])
            return audit, call

        def advisories(view):
            rows = []
            for ref in view.order:
                event = view.events[ref]
                if event["kind"] != "runtime.clock":
                    continue
                detail = view.detail(ref)
                if facts := detail["facts"].get("ni5_advisory"):
                    rows.append(dict(ref=ref, owner=[event["epoch"], event["grant"]],
                                     refs=list(parents(event, detail)), trial=facts["trial"],
                                     probability=facts["probability"], authority=facts["authority"]))
            return rows

        async with self.env(**options) as (_, _, first, provider):
            old_audit, old = await completed(first)
            self.assertEqual(advisories(journal), [])
            if arm == "same_owner":
                old["collected_at"] = millis()
                await old_audit.collect()
            self.assertFalse(provider.calls)
            self.assertFalse(first.ledger.pending())

        successor = None
        if arm != "same_owner":
            self.clock.advance(3)
            async with self.env(**options) as (_, _, second, provider):
                successor = [journal.epoch, journal.grant]
                self.assertNotEqual(old["owner"], successor)
                old["collected_at"] = millis()
                await old_audit.collect()
                self.assertEqual(advisories(journal), [])
                if arm == "restart_with_new_shadow":
                    new_audit, new = await completed(second)
                    self.assertEqual(new["owner"], successor)
                    new["collected_at"] = millis()
                    await new_audit.collect()
                self.assertFalse(provider.calls)
                self.assertFalse(second.ledger.pending())

        cold = replay(self.control)
        with self.open() as machine:
            predictions = predict.report(machine.db)["predictions"]
        write(dict(arm=arm, old=old, successor=successor, new=new, advisories=advisories(cold),
                   replay=cold.checksum() == journal.checksum(), actions=len(cold.items("action")),
                   predictions=len(predictions), compute=len(cold.items("unit"))))
