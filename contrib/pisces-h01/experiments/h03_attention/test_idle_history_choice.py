"""Beta.2: selection from acquired history, not generation of novel goals."""
import asyncio
import unittest

import test_managed_direct
from deep_fixture import HTTP, chat, profile
from test_native_sources import AsyncCase, Scheduling, Threads, invoke, message

from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek


class IdleHistoryChoice(AsyncCase):
    setUp = test_managed_direct.Direct.setUp

    def exercise(self, *, revise_source):
        async def run(j, tid, gate, acquisition_adapter):
            threads = Threads(j)
            source = threads.open()
            token = test_managed_direct.nonce(10)
            sample = "Observation reading " + token
            acquired = await gate.inbox.receive(message(source, 1, sample, affects=("sample",)))
            observation = j.get("inbox", acquired, required=True)
            result = await gate.submit(invoke(source, depends=("sample",)))
            self.assertTrue(result.usable)
            acquisition = j.get("unit", result.id, required=True)
            self.assertIn(acquired, acquisition.data["manifest"]["shown"])
            self.assertIn(sample, str(acquisition_adapter.calls[-1][1]))

            # Fixture projects an actual presented observation into a signed
            # local workset. No assertion that the model authored this note.
            threads.revise(source, 1, {"note": sample}, refs=[observation.ref, acquisition.ref])
            source_ref = threads.get(source)[1].ref
            threads.revise(tid, 1, {
                "continuations": ["Check what follows from " + token],
                "impression": {"cue": token, "statement": "Revisit the acquired sample.",
                               "assessment": "tentative", "supports": [source_ref], "challenges": []},
            }, impression_refs=[source_ref])
            original = threads.get(tid)[1]
            threads.transition(tid, 2, "dormant", "no unfinished external request")
            if revise_source:
                # The subject/workset remains identical; only the cited sample
                # now points to obsolete evidence. Use the signed source path.
                threads.revise(source, 2, {"note": "Calibration invalidated " + token})
            source_thread, _ = threads.get(source)
            threads.transition(source, source_thread.version, "archived", "retain historical evidence")
            count = gate.ledger.remaining()
            entered, release = asyncio.Event(), asyncio.Event()

            async def answer(_calls):
                entered.set()
                await asyncio.wait_for(release.wait(), 15)
                return chat("A pre-interruption interpretation.")

            http = HTTP(answer)
            gate.providers["deepseek"] = DeepSeek(acquisition_adapter.profile, http)
            async with Host(gate, self.native) as host:
                owner = Cognition(host, direct=Paired(host, self.store, self.start))
                host.authorize = owner.authorize
                self.assertEqual(await gate.inbox.project(owner.route), 1)
                self.assertFalse(list(gate.inbox.relevant(tid)))
                self.assertFalse(owner.dm.ready())
                self.assertEqual(threads.get(tid)[1], original)
                await owner.opportunity()
                try:
                    if revise_source:
                        self.assertIsNone(owner.foreground)
                        self.assertEqual(gate.ledger.remaining(), count)
                        self.assertEqual(http.calls, [])
                        self.assertFalse(entered.is_set())
                        self.assertEqual(threads.get(tid)[0].data["state"], "dormant")
                        return
                    await asyncio.wait_for(entered.wait(), 15)
                    _, marker, _ = gate.image_cognition._idle_state()
                    self.assertEqual(owner.current[0], tid)
                    self.assertEqual(marker["active"]["kind"], "wander")
                    self.assertEqual(set(marker["active"]["refs"]), {original.ref, source_ref})
                    self.assertEqual(marker["activation"]["workset"], original.ref)
                    new = await gate.inbox.receive(message(
                        tid, 2, "A new independent measurement arrived.", affects=("sample",)))
                    await gate.inbox.project(owner.route)
                    self.assertTrue(gate.active.stopped)
                    self.assertNotIn(new, gate.active.packet.manifest["shown"])
                    self.assertTrue(gate.ledger.pending())
                finally:
                    release.set()
                outcome = await asyncio.wait_for(owner.foreground, 15)
                self.assertEqual((outcome.thread, outcome.finish), (tid, "yield"))
                await owner.finish()
                self.assertEqual(len(http.calls), 1)
                self.assertEqual(threads.get(tid)[1], original)
                self.assertFalse(j.items("action"))
                self.assertFalse(gate.ledger.pending())

        cfg = Scheduling(image_cognition=True, shared_mind=True, unified_agency=True)
        self.drive(run, profile=profile(), scheduling=cfg,
                   options={"workspace": True}, paired_dm=True)

    def test_acquired_source_enables_quiet_revisit(self):
        self.exercise(revise_source=False)

    def test_source_revision_suppresses_revisit(self):
        self.exercise(revise_source=True)


if __name__ == "__main__":
    unittest.main()
