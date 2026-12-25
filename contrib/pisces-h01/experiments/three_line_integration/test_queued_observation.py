"""Pending edits fence the exact signed observation in a native shared frame."""

import asyncio
from dataclasses import replace

from continuity_fixture import AsyncCase, invoke
from test_common_intention import opts
from test_managed_native import until
from test_workspace import continuity

from pisces_h01.continuity.inbox import Observation, stream_fence
from pisces_h01.continuity.threads import Threads


class QueuedObservation(AsyncCase):
    def test_pending_edit_invalidates_only_the_presented_observation(self):
        async def run(journal, subject, gate, provider):
            other = Threads(journal).open("Independent station")
            primary = Observation("synthetic.station.reading", "primary", 1, journal.clock(),
                                  "Gauge west", "synthetic", threads=(subject,), coverage="covered")
            unrelated = replace(primary, segment="unrelated", threads=(other,))
            await gate.inbox.receive(unrelated)
            await gate.inbox.receive(primary)
            original = journal.get("inbox", primary.id, required=True)
            request = await gate.submit(invoke(subject, preferred_backend="codex"))
            self.assertTrue(request.usable)
            packet, wire = provider.calls[-1]
            linked = [card for card in continuity(wire)["image_workspace"]
                      if card["kind"] == "observation" and card["body"]["source_refs"] == [original.ref]]
            self.assertEqual(len(linked), 1)
            self.assertTrue(gate.valid(packet.envelope))

            async def revise(observation, *, valid_while_pending):
                edited = replace(observation, phase="edited", revision=2, content="Gauge east")
                pending = None
                try:
                    async with gate.inbox.lock:
                        pending = asyncio.create_task(gate.inbox.receive(edited))
                        await until(lambda: stream_fence(edited.stream) in gate.inbox.deps.pending)
                        self.assertIsNone(journal.get("inbox", edited.id))
                        self.assertTrue(journal.get("stream", edited.stream).data["id"] == observation.id)
                        self.assertEqual(gate.valid(packet.envelope), valid_while_pending)
                finally:
                    if pending is not None:
                        await pending
                self.assertIsNotNone(journal.get("inbox", edited.id))

            await revise(unrelated, valid_while_pending=True)
            await revise(primary, valid_while_pending=False)
            self.assertFalse(gate.valid(packet.envelope))
            self.assertFalse(journal.items("action"))

        self.drive(run, **opts())
